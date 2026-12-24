// pgs_manifold_kernels_cuda.cu: solvePassKernel<PassType> - one colour of one Gauss-Seidel pass over the contacts (push
// or relax: a file per pass sets PASS_TYPE and includes this one; the warm start is integrateVelocitiesWarmKernel's).
// One warp per cell of the colour, the lanes spread over one batch at a time; cells of one colour share no dynamic
// body, and within a cell the constraints of one batch do not either, so no atomics.
// (CUDA's warp is a 32-invocation workgroup here. Its __syncwarp between batches is storageBarrier(), which also
// makes a batch's writes to the bodies' states visible to the next batch's lanes. The cell's count and its number of
// batches come from storage, so they go through workgroupUniformLoad: the early return and the batch loop around the
// barrier stay uniform, as WGSL needs. Left out: see pgs_params.wgsl.)
#include "pgs/pgs_params.wgsl"

struct Bodies2 { vA: vec3<f32>, wA: vec3<f32>, vB: vec3<f32>, wB: vec3<f32> }

// Twist friction about the normal, then the central friction, bounded by this pass's normal impulses. The relax pass
// always runs it; the push pass too with Params::pushPassFriction. Both work on the same accumulators (friction.xy,
// centerA.w), which are warm-started.
fn solveFriction(idx: i32, normal: vec3<f32>, friction: f32, totalNormalImpulse: f32, totalTwistLimit: f32, mA: f32,
                 mB: f32, iA: M3, iB: M3, s: ptr<function, Bodies2>) {
  let t1w = constraints[idx].tangent1;
  let t2w = constraints[idx].tangent2;
  let centerA = constraints[idx].centerA;
  // Twist friction about the normal
  {
    let twistSpeed = dotv(normal, (*s).wB - (*s).wA);
    let maxImpulse = friction * totalTwistLimit;
    let old = centerA.w;
    let impulse = min(max(old - t2w.w * twistSpeed, -maxImpulse), maxImpulse);
    constraints[idx].centerA.w = impulse;
    let delta = impulse - old;
    (*s).wA = (*s).wA - mulMV(iA, delta * normal);
    (*s).wB = (*s).wB + mulMV(iB, delta * normal);
  }
  // Central friction: one coupled 2D impulse at the friction centre
  {
    let t1 = v3(t1w);
    let t2 = v3(t2w);
    let rA = v3(centerA);
    let rB = v3(constraints[idx].centerB);
    let vr = ((*s).vB + crossv((*s).wB, rB)) - ((*s).vA + crossv((*s).wA, rA));
    let vt1 = dotv(vr, t1);
    let vt2 = dotv(vr, t2);
    let K = constraints[idx].tangentMass;
    let old = constraints[idx].friction;
    var n1 = old.x - (K.x * vt1 + K.y * vt2);
    var n2 = old.y - (K.y * vt1 + K.z * vt2);
    let maxImpulse = friction * totalNormalImpulse;
    let lengthSquared = n1 * n1 + n2 * n2;
    if (lengthSquared > maxImpulse * maxImpulse) {
      let scale = maxImpulse / sqrt(lengthSquared);
      n1 *= scale;
      n2 *= scale;
    }
    constraints[idx].friction = vec4<f32>(n1, n2, old.z, old.w);

    let Pf = (n1 - old.x) * t1 + (n2 - old.y) * t2;
    (*s).vA = (*s).vA - mA * Pf;
    (*s).wA = (*s).wA - mulMV(iA, crossv(rA, Pf));
    (*s).vB = (*s).vB + mB * Pf;
    (*s).wB = (*s).wB + mulMV(iB, crossv(rB, Pf));
  }
}

// One manifold, one pass: push or relax (PASS_TYPE). (CUDA's impulse vector P is Pn/Pf here: P is the uniform.)
fn solveManifold(idx: i32) {
  // A manifold with a robot link: b4_GpuArticulationsCUDA's passes solve it.
  if (constraints[idx].centerB.w != 0.0) {
    return;
  }
  let pointCount = constraints[idx].pointCount;
  if (pointCount <= 0) {
    return;   // (a filtered contact: nothing to solve, and its accumulators are zero)
  }
  let a = constraints[idx].bodyA;
  let b = constraints[idx].bodyB;
  let mA = masses[a].invI[0].w;
  let mB = masses[b].invI[0].w;
  let iA = loadMat(masses[a].invI[0], masses[a].invI[1], masses[a].invI[2]);
  let iB = loadMat(masses[b].invI[0], masses[b].invI[1], masses[b].invI[2]);
  var s = Bodies2(v3(states[a].v), v3(states[a].w), v3(states[b].v), v3(states[b].w));
  let dqA = quat(states[a].dq);
  let dqB = quat(states[b].dq);
  let dp = v3(states[b].dp) - v3(states[a].dp);
  let normal4 = constraints[idx].normal;
  let normal = v3(normal4);
  let isStatic = constraints[idx].friction.z > 0.0;   // frictionIsStatic
  let pushWeight = constraints[idx].tangentMass.w;
  let leverArm = constraints[idx].leverArm;
  var soft = contactSoftness();
  if (isStatic) {
    soft = staticSoftness();
  }
  var normalImpulse = constraints[idx].normalImpulse;
  var totalNormalImpulse = 0.0;
  var totalTwistLimit = 0.0;
  for (var k = 0; k < pointCount; k++) {
    let rA4 = constraints[idx].rA[k];
    let rB4 = constraints[idx].rB[k];
    let rA = v3(rA4);
    let rB = v3(rB4);
    let ds = dp + (rotate(dqB, rB) - rotate(dqA, rA));
    let sep = dotv(ds, normal) + rA4.w;
    var velocityBias = 0.0;
    var massScale = 1.0;
    var impulseScale = 0.0;
    if (sep > 0.0) {
      velocityBias = sep * P.p_invH;  // speculative
    } else if (PASS_TYPE == PASS_PUSH) {
      if (isStatic && P.p_staticContactErp > 0.0) {
        velocityBias = max(P.p_staticContactErp * P.p_invH * sep, -P.p_contactSpeed);  // rigid (Bullet's)
      } else {
        // (a reduced manifold's points push as the support points they stand for - a stiffer spring, the same rigid
        // response - at most half the overlap out in a sub-step)
        let rate = soft.massScale * soft.biasRate;
        let weight = min(max(pushWeight, 1.0), 0.5 / max(rate * P.p_h, 1e-9));
        velocityBias = max(weight * rate * sep, -P.p_contactSpeed);
        massScale = soft.massScale;
        impulseScale = soft.impulseScale;
      }
    }
    let vn = dotv((s.vB + crossv(s.wB, rB)) - (s.vA + crossv(s.wA, rA)), normal);
    let old = normalImpulse[k];
    let impulse = max(old - rB4.w * (massScale * vn + velocityBias) - impulseScale * old, 0.0);
    normalImpulse[k] = impulse;
    totalNormalImpulse += impulse;
    totalTwistLimit += leverArm[k] * impulse;

    let Pn = (impulse - old) * normal;
    s.vA = s.vA - mA * Pn;
    s.wA = s.wA - mulMV(iA, crossv(rA, Pn));
    s.vB = s.vB + mB * Pn;
    s.wB = s.wB + mulMV(iB, crossv(rB, Pn));
  }
  constraints[idx].normalImpulse = normalImpulse;
  if (PASS_TYPE == PASS_RELAX && P.p_deferNormalImpulseAccumulation == 0) {
    constraints[idx].totalNormalImpulse = constraints[idx].totalNormalImpulse +
        select(vec4<f32>(0.0), normalImpulse, vec4<i32>(0, 1, 2, 3) < vec4<i32>(pointCount));
  }
  if (PASS_TYPE == PASS_RELAX || P.p_pushPassFriction != 0) {
    solveFriction(idx, normal, normal4.w, totalNormalImpulse, totalTwistLimit, mA, mB, iA, iB, &s);
  }

  // Static bodies stay at rest.
  if (mA != 0.0) {
    states[a].v = f4(s.vA, 0.0);
    states[a].w = f4(s.wA, 0.0);
  }
  if (mB != 0.0) {
    states[b].v = f4(s.vB, 0.0);
    states[b].w = f4(s.wB, 0.0);
  }
}

var<workgroup> cellCount: u32;
var<workgroup> cellBatches: i32;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let lIdx = i32(lid.x);
  let wgIdx = i32(wid.x);
  let colour = P.colour;
  let grid = P.grid;
  let grid2d = grid.y == 1;
  if (colour >= 0 && wgIdx >= grid.x * grid.y * grid.z / select(8, 4, grid2d)) {
    return;
  }

  let layer = max((grid.x * grid.y) / 4, 1);
  let zIdx = (wgIdx / layer) * 2 + ((colour & 4) >> 2u);
  let remain = wgIdx % layer;
  let yIdx = (remain / (grid.x / 2)) * 2 + ((colour & 2) >> 1u);
  let xIdx = (remain % (grid.x / 2)) * 2 + (colour & 1);
  var cellIdx = xIdx + yIdx * grid.x + zIdx * (grid.x * grid.y);
  if (grid2d) {
    cellIdx = (wgIdx % (grid.x / 2)) * 2 + (colour & 1) + ((wgIdx / (grid.x / 2)) * 2 + ((colour & 2) >> 1u)) * grid.x;
  }
  if (colour < 0) {
    cellIdx = wgIdx;
  }

  // (gN[cellIdx] and batchSizes[cellIdx], read by one lane and shared uniformly)
  if (lIdx == 0) {
    cellCount = gN[cellIdx];
    cellBatches = batchSizes[cellIdx];
  }
  if (workgroupUniformLoad(&cellCount) == 0u) {
    return;
  }

  let maxBatch = workgroupUniformLoad(&cellBatches);
  let start = i32(gOffsets[cellIdx]);
  let end = start + i32(gN[cellIdx]);

  var idx = start + lIdx;
  for (var batch = 0; batch < maxBatch; batch++) {
    for (; idx < end && constraints[idx].batch == batch; idx += kSolveWidth) {
      solveManifold(idx);
    }
    storageBarrier();   // __syncwarp()
  }
}

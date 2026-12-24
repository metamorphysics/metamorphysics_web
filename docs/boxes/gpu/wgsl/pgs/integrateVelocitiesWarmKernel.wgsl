// pgs_manifold_kernels_cuda.cu: integrateVelocitiesWarmKernel - per body gravity, Pade damping and the implicit
// gyroscopic solve, then its side of its manifolds' warm start: refs[ranges[i].x .. ranges[i].y) are the manifolds the
// body is in, 2 x constraint + side.
#include "pgs/pgs_params.wgsl"
#include "pgs/body_flags.wgsl"

fn integrateVelocity(i: i32) {
  let invMass = masses[i].invI[0].w;
  if (invMass == 0.0) {
    return;
  }

  let s = states[i];
  let h = P.p_h;
  var v = v3(s.v);
  var w = v3(s.w);

  var linDamp = P.p_linearDamping;
  var angDamp = P.p_angularDamping;
  var gravFactor = 1.0;
  var dofs = DOF_ALL;
  if ((P.p_bodyProps_lo | P.p_bodyProps_hi) != 0u) {
    gravFactor = bodyProps[i].gravityFactor;
    if (bodyProps[i].linearDamping >= 0.0) {
      linDamp = bodyProps[i].linearDamping;
    }
    if (bodyProps[i].angularDamping >= 0.0) {
      angDamp = bodyProps[i].angularDamping;
    }
    dofs = bodyProps[i].allowedDofs;
  }
  let linearDamping = 1.0 / (1.0 + h * linDamp);
  let angularDamping = 1.0 / (1.0 + h * angDamp);
  v = (h * gravFactor) * v3(P.p_gravity) + linearDamping * v;
  w = angularDamping * w;

  if (P.p_enableGyroscopic != 0) {
    let q = mulQuat(quat(s.dq), quat(bodies[i].quat));
    let m = masses[i];
    let i00 = m.localI[0].x;
    let i01 = m.localI[0].y;
    let i02 = m.localI[0].z;
    let i11 = m.localI[1].y;
    let i12 = m.localI[1].z;
    let i22 = m.localI[2].z;

    let omega1 = invRotate(q, w);
    var omega2 = omega1;

    // One Newton iteration (B4_GYROSCOPIC_ITERATIONS) on I * (w2 - w1) + h * cross(w2, I * w2) = 0, in local
    // coordinates.
    let w1 = omega2.x;
    let w2 = omega2.y;
    let w3 = omega2.z;
    let Iw1 = i00 * w1 + i01 * w2 + i02 * w3;
    let Iw2 = i01 * w1 + i11 * w2 + i12 * w3;
    let Iw3 = i02 * w1 + i12 * w2 + i22 * w3;
    let dw = omega2 - omega1;
    let b = vec3<f32>(i00 * dw.x + i01 * dw.y + i02 * dw.z + h * (w2 * Iw3 - w3 * Iw2),
                      i01 * dw.x + i11 * dw.y + i12 * dw.z + h * (w3 * Iw1 - w1 * Iw3),
                      i02 * dw.x + i12 * dw.y + i22 * dw.z + h * (w1 * Iw2 - w2 * Iw1));
    let cx = vec3<f32>(i00 + h * (w2 * i02 - w3 * i01), i01 + h * (w3 * i00 - w1 * i02 - Iw3),
                       i02 + h * (w1 * i01 - w2 * i00 + Iw2));
    let cy = vec3<f32>(i01 + h * (w2 * i12 - w3 * i11 + Iw3), i11 + h * (w3 * i01 - w1 * i12),
                       i12 + h * (w1 * i11 - w2 * i01 - Iw1));
    let cz = vec3<f32>(i02 + h * (w2 * i22 - w3 * i12 - Iw2), i12 + h * (w3 * i02 - w1 * i22 + Iw1),
                       i22 + h * (w1 * i12 - w2 * i02));
    omega2 = omega2 - solve3(cx, cy, cz, b);
    w = rotate(q, omega2);
  }

  if (dofs != DOF_ALL) {
    v = v * freeAxes(dofs);
    w = w * freeAxes(dofs >> 3u);
  }

  states[i].v = f4(v, 0.0);
  states[i].w = f4(w, 0.0);
}

// warmStartBody: the cached normal impulses at the points, the friction at the friction centre, the twist about the
// normal, in the order of the manifolds in refs
fn warmStartBody(i: i32) {
  let r = ranges[i];
  if (r.y <= r.x) {
    return;
  }
  let m = masses[i].invI[0].w;
  let I = loadMat(masses[i].invI[0], masses[i].invI[1], masses[i].invI[2]);
  var v = v3(states[i].v);
  var w = v3(states[i].w);
  for (var j = r.x; j < r.y; j++) {
    let idx = refs[j] >> 1u;
    let onA = (refs[j] & 1) == 0;
    let side = select(1.0, -1.0, onA);
    let normal = v3(constraints[idx].normal);
    let pointCount = constraints[idx].pointCount;
    let normalImpulse = constraints[idx].normalImpulse;
    let fr = constraints[idx].friction;
    let F = fr.x * v3(constraints[idx].tangent1) + fr.y * v3(constraints[idx].tangent2);
    let T = constraints[idx].centerA.w * normal;
    for (var k = 0; k < pointCount; k++) {
      let Pn = normalImpulse[k] * normal;
      let arm = select(v3(constraints[idx].rB[k]), v3(constraints[idx].rA[k]), onA);
      w = w + side * mulMV(I, crossv(arm, Pn));
      v = v + (side * m) * Pn;
    }
    let centre = select(v3(constraints[idx].centerB), v3(constraints[idx].centerA), onA);
    w = w + side * mulMV(I, crossv(centre, F));
    v = v + (side * m) * F;
    w = w + side * mulMV(I, T);
  }
  states[i].v = f4(v, 0.0);
  states[i].w = f4(w, 0.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  for (var i = i32(gid.x); i < P.n; i += i32(P.gridX) * kBodyBlock) {
    integrateVelocity(i);
    warmStartBody(i);
  }
}

// dat_kernels_cuda.cu: datApplyTruncation - the step's result: a projected body's candidate, or, where the last round
// still failed, the paper's truncation of every body. (Left out: collision worlds, the projector with rotation, the
// paper's velocities from the truncated displacement.)
#include "dat/dat_math.wgsl"
#include "dat/dat_scale_back.wgsl"
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = i32(gid.x);
  if (b >= P.numBodies || (notNull(14u) && atomicLoad(&counters[P.gate_off]) <= 0)) {   // (gated)
    return;
  }
  if (bodies[b].invMass <= 0.0) {
    return;
  }
  var isotropic = P.isotropicAll;
  if (P.perBody != 0) {
    isotropic = isoBody[b];
  }
  if (P.motionHistory != 0) {   // (the solver's motion, for the next step's reach)
    let st = rotationDelta(quat0[b], bodies[b].quat);
    lastMotion[b] = len3(bodies[b].pos.xyz - pos0[b].xyz) + abs(st.angle) * radius[b];
  }
  var allBack = P.everyone != 0 || atomicLoad(&counters[P.failures_off + P.last]) > 0;
  if (P.perTable != 0 && P.everyone == 0) {   // (only the tables a body of which still fell back in the last round)
    allBack = worldFailed[0] != 0;
  }
  if (!allBack && fallback_[b] == 0) {
    if (projected[b] != 0) {   // (the solver's rotation and angular velocity are kept)
      bodies[b].pos = vec4<f32>(candPos[b].xyz, bodies[b].pos.w);
      bodies[b].linVel = vec4<f32>(candVel[b].xyz, bodies[b].linVel.w);
      atomicAdd(&counters[P.stats_off + 0], 1);
    }
    return;
  }
  let r = scaleBack(b, isotropic);
  if (r.held) {
    atomicAdd(&counters[P.stats_off + 2], 1);
  }
  if (r.t >= 1.0) {
    return;
  }
  bodies[b].pos = vec4<f32>(r.p, bodies[b].pos.w);
  bodies[b].quat = r.q;
  let s = select(r.t, 1.0, r.held);   // the solver's velocities: as they are when held by the isotropic bound alone
  bodies[b].linVel = vec4<f32>(s * bodies[b].linVel.xyz, bodies[b].linVel.w);
  bodies[b].angVel = vec4<f32>(s * bodies[b].angVel.xyz, bodies[b].angVel.w);
  atomicAdd(&counters[P.stats_off + 1], 1);
  if (r.t <= 0.0) {
    atomicAdd(&counters[P.stats_off + 3], 1);
  }
  if (P.everyone == 0 && fallback_[b] == 0) {
    atomicAdd(&counters[P.stats_off + 4], 1);
  }
  atomicMin(&counters[P.minT_off], bitcast<i32>(r.t));   // (non-negative floats order as their bits)
}

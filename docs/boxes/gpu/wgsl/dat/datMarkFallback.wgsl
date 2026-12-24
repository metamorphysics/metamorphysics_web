// dat_kernels_cuda.cu: datMarkFallback - each round: a body still across a plane, or outside the isotropic bound,
// falls back to the paper's truncation. (Left out: collision worlds - every body is in world 0.)
#include "dat/dat_math.wgsl"
#include "dat/dat_scale_back.wgsl"
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = i32(gid.x);
  if (b >= P.numBodies || (notNull(8u) && atomicLoad(&counters[P.gate_off]) <= 0)) {   // (gated)
    return;
  }
  if (bodies[b].invMass <= 0.0 || fallback_[b] != 0) {
    return;
  }
  var isotropic = P.isotropicAll;
  if (P.perBody != 0) {
    isotropic = isoBody[b];
  }
  var failed = any(bodyKey[b] != vec2<u32>(0u, 0u));
  if (!failed && isotropic > 0.0) {
    let turn = rotationDelta(quat0[b], bodies[b].quat);
    failed = len3(candPos[b].xyz - pos0[b].xyz) + abs(turn.angle) * radius[b] > isotropic;
  }
  if (failed) {
    let r = scaleBack(b, isotropic);
    fbPos[b] = vec4<f32>(r.p, fbPos[b].w);
    fbQuat[b] = r.q;
    fallback_[b] = 1;
    atomicAdd(&counters[P.failures_off + P.round_], 1);
    if (P.round_ == P.last) {
      atomicStore(&worldFailed[0], 1);
    }
  }
}

// dat_kernels_cuda.cu: datBodyReach - each body's own reach from its own motion bound, within [base, maxReach]; a
// static body's base. (Left out: baseBodies, a speculative distance of a body's own.)
#include "dat/dat_math.wgsl"
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = i32(gid.x);
  if (b >= P.numBodies) {
    return;
  }
  var r = P.base;
  if (bodies[b].invMass > 0.0) {
    let v = bodies[b].linVel.xyz;
    let w = bodies[b].angVel.xyz;
    let m = mx((len3(v) + len3(w) * radius[b]) * P.dt + P.gravity * P.dt * P.dt, lastMotion[b]);
    r = mx(P.base, mn(P.maxReach, P.scale * m));
  }
  reachBodies[b] = r;
  atomicMax(&counters[P.reachMax_off], bitcast<i32>(r));   // (non-negative floats order as their bits)
}

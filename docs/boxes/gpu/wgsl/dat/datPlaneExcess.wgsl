// dat_kernels_cuda.cu: datPlaneExcess - per plane side: how far its hull's vertices are across its end-of-step plane
// at the body's candidate pose; a body's key becomes its most-crossed plane (the excess in the high word, the plane
// side in the low word). WGSL has no 64-bit atomics: this pass takes the maximum of the high words, datPlaneKey (the
// same launch again) that of the low words of the planes whose high word it is - the same key.
#include "dat/dat_math.wgsl"
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x);
  if (i >= P.numPlanes || (notNull(4u) && counters[P.gate_off] <= 0)) {   // (gated: a pass the device skips)
    return;
  }
  let b = planeBody[i];
  if (b < 0) {
    return;
  }
  let n = planeN[i].xyz;
  let limit = planeLimit[i];
  let pc = candPos[b].xyz;
  let qc = candQuat[b];
  var worst = -1.0e30;
  for (var k = planeStart[i]; k < planeEnd[i]; k++) {
    worst = mx(worst, d3(n, pc + qrotate(qc, vertices[k].xyz)) - limit);
  }
  excess[i] = worst;
  if (worst > EXCESS_TOL) {
    atomicMax(&bodyKey[2 * b + 1], u32(mn(worst, 0.2) * EXCESS_SCALE));
  }
}

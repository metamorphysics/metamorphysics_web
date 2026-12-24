// The second half of datPlaneExcess (see there): the low word of each body's key.
#include "dat/dat_math.wgsl"
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x);
  if (i >= P.numPlanes || (notNull(4u) && counters[P.gate_off] <= 0)) {
    return;
  }
  let b = planeBody[i];
  if (b < 0) {
    return;
  }
  let worst = excess[i];
  if (worst > EXCESS_TOL && u32(mn(worst, 0.2) * EXCESS_SCALE) == atomicLoad(&bodyKey[2 * b + 1])) {
    atomicMax(&bodyKey[2 * b], u32(i));
  }
}

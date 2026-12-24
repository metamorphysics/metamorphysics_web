// pgs_manifold_kernels_cuda.cu: warmRefKeysKernel - two keys per constraint slot, a side's body if it is dynamic (else
// the sentinel, sorted to the end), each with its reference 2 x constraint + side.
#include "pgs/pgs_common.wgsl"

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x);
  if (i >= P.capacity) {
    return;
  }
  var n = P.capacity;
  if (notNull(2u)) {
    n = min(gCount[0], P.capacity);
  }
  var ka = P.sentinel;
  var kb = P.sentinel;
  if (i < n && constraints[i].centerB.w == 0.0) {
    let a = constraints[i].bodyA;
    let b = constraints[i].bodyB;
    if (masses[a].invI[0].w != 0.0) {
      ka = u32(a);
    }
    if (masses[b].invI[0].w != 0.0) {
      kb = u32(b);
    }
  }
  keys[2 * i] = ka;
  refs[2 * i] = 2 * i;
  keys[2 * i + 1] = kb;
  refs[2 * i + 1] = 2 * i + 1;
}

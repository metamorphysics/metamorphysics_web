// pgs_manifold_kernels_cuda.cu: storeImpulsesKernel - the accumulated impulses go into a compact record per manifold
// (WarmImpulse), at the manifold's cache slot that prepareContacts wrote; the cache is in key order already
// (sortedSlots). Left out: unsorted slots and friction anchors.
#include "pgs/pgs_common.wgsl"

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var n = P.n;
  if (notNull(6u)) {
    n = min(n, gCount[0]);
  }
  let i = i32(gid.x);
  if (i >= n) {
    return;
  }
  let friction = constraints[i].friction;
  var w: WarmImpulse;
  w.normal = constraints[i].normalImpulse;
  w.friction = f4(friction.x * v3(constraints[i].tangent1) + friction.y * v3(constraints[i].tangent2),
                  constraints[i].centerA.w);
  impulses[contacts[i].unused1] = w;
}

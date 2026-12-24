// pgs_manifold_kernels_cuda.cu: filterContactsKernel - a contact of a disabled or deleted body, or of two bodies whose
// collision groups and masks do not take each other, loses its points (worldNormalOnB.w 0).
// (Left out: filterPairs and sensors.)
const BODY_FLAG_SENSOR: u32 = 2u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var n = P.capacity;
  if (notNull(2u)) {
    n = min(max(gNumContacts[0], 0), P.capacity);
  }
  let i = i32(gid.x);
  if (i >= n) {
    return;
  }
  if (i32(contacts[i].worldNormalOnB.w) <= 0) {
    return;
  }
  let a = abs(contacts[i].bodyAPtrAndSignBit);
  let b = abs(contacts[i].bodyBPtrAndSignBit);
  if (!notNull(3u) || a >= P.numBodyProps || b >= P.numBodyProps) {
    return;
  }
  let flags = bodyProps[a].flags | bodyProps[b].flags;
  if ((flags & (BODY_FLAG_DISABLED | BODY_FLAG_DELETED | BODY_FLAG_SENSOR)) != 0u ||
      (bodyProps[a].collisionGroup & bodyProps[b].collisionMask) == 0u ||
      (bodyProps[b].collisionGroup & bodyProps[a].collisionMask) == 0u) {
    contacts[i].worldNormalOnB.w = 0.0;
  }
}

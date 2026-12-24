// dat_kernels_cuda.cu: datIsoFromReach - each body's isotropic bound: scale x its reach. (Left out: mask.)
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = i32(gid.x);
  if (b >= P.numBodies) {
    return;
  }
  isoBody[b] = P.scale * reach[select(0, b, P.perBody != 0)];
}

// pgs_manifold_kernels_cuda.cu: warmRangesKernel - each body's [begin, end) in the sorted refs (zeroed before: none).
// (Two invocations write one body's range, its x and its y: `ranges` is an array of i32 here, so that neither writes
// the other's half.)
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let j = i32(gid.x);
  if (j >= P.total) {
    return;
  }
  let k = keys[j];
  if (k == P.sentinel) {
    return;
  }
  if (j == 0 || keys[max(j - 1, 0)] != k) {
    ranges[2u * k] = j;
  }
  if (j == P.total - 1 || keys[min(j + 1, P.total - 1)] != k) {
    ranges[2u * k + 1u] = j + 1;
  }
}

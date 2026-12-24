// NOT A CUDA KERNEL: what the CUDA engine clears and copies between its kernels (cudaMemsetAsync, cudaMemcpyAsync), in
// one launch at the step's start, so that a step is one compute pass: the counts, DaT's failures, fallbacks and world
// flag, the bodies' warm start ranges, and the count of the manifolds kept by the step before.
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x);
  if (i < P.numBodies) {
    ranges[2 * i] = 0;
    ranges[2 * i + 1] = 0;
    fallback_[i] = 0;
  }
  if (i == 0) {
    numPrevWarm[0] = contactCount[0];
    pairCount[0] = 0;
    contactCountRaw[0] = 0;
    worldFailed[0] = 0;
    for (var k = 0; k < 8; k++) {
      datCounters[k] = 0;   // (failures per round)
    }
    ruler[0] = -2147483647;   // (this step's closest pairs)
    ruler[1] = -2147483647;
  }
}

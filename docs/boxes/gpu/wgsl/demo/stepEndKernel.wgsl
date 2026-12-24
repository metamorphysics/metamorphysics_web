// NOT A CUDA KERNEL: the step's end - counts for the page: ruler[4], the steps with an overlap; [5], [6] the most pairs
// and contacts found (past the buffers' room: some were lost); [7], [8] this step's.
@compute @workgroup_size(1)
fn main() {
  if (ruler[0] > 0) {
    ruler[4]++;
  }
  ruler[5] = max(ruler[5], pairCount[0]);
  ruler[6] = max(ruler[6], contactCountRaw[0]);
  ruler[7] = pairCount[0];
  ruler[8] = contactCountRaw[0];
}

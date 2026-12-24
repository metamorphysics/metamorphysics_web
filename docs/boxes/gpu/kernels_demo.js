// The kernels that are not Bullet 4's: the warm start's radix sort (CUB's on CUDA), the clears and copies between the
// kernels, and the demo's own (the dragged box's spring, the ruler). See kernels.js.
export const DEMO_KERNELS = {
  warmSortCountKernel: {
    file: 'pgs/warmSortCountKernel.wgsl', block: [256, 1, 1], notCuda: true,
    args: [['keysIn', 'ptr', 'u32'], ['histogram', 'ptr', 'u32'], ['n', 'i32'], ['startBit', 'i32'], ['endBit', 'i32'],
      ['gCount', 'ptr', 'i32']],
  },
  warmSortScatterKernel: {
    file: 'pgs/warmSortScatterKernel.wgsl', block: [256, 1, 1], notCuda: true,
    args: [['keysIn', 'ptr', 'u32'], ['valuesIn', 'ptr', 'i32'], ['histogram', 'ptr', 'u32'], ['keysOut', 'ptr', 'u32'],
      ['valuesOut', 'ptr', 'i32'], ['keysPad', 'ptr', 'u32'], ['valuesPad', 'ptr', 'i32'], ['n', 'i32'], ['startBit', 'i32'],
      ['endBit', 'i32'], ['lastPass', 'i32'], ['gCount', 'ptr', 'i32']],
  },
  stepStartKernel: {
    file: 'demo/stepStartKernel.wgsl', block: [64, 1, 1], notCuda: true,
    args: [['numBodies', 'i32'], ['contactCount', 'ptr', 'i32'], ['numPrevWarm', 'ptr', 'i32'], ['pairCount', 'ptr', 'i32'],
      ['contactCountRaw', 'ptr', 'i32'], ['worldFailed', 'ptr', 'i32'], ['datCounters', 'ptr', 'i32'], ['ranges', 'ptr', 'i32'],
      ['fallback_', 'ptr', 'i32'], ['ruler', 'ptr', 'i32']],
  },
  dragKernel: {
    file: 'demo/dragKernel.wgsl', block: [1, 1, 1], notCuda: true,
    args: [['bodies', 'ptr', 'Body'], ['states', 'ptr', 'BodyState'], ['drag', 'ptr', 'vec4<f32>'], ['h', 'f32']],
  },
  rulerKernel: {
    file: 'demo/rulerKernel.wgsl', block: [64, 1, 1], notCuda: true,
    args: [['pairs', 'ptr', 'vec4<i32>'], ['numPairs', 'ptr', 'i32'], ['bodies', 'ptr', 'Body'], ['localAabbs', 'ptr', 'Aabb'],
      ['bodyProps', 'ptr', 'BodyProperties'], ['ruler', 'ptr', 'atomic<i32>'], ['capacity', 'i32']],
  },
  stepEndKernel: {
    file: 'demo/stepEndKernel.wgsl', block: [1, 1, 1], notCuda: true,
    args: [['pairCount', 'ptr', 'i32'], ['contactCountRaw', 'ptr', 'i32'], ['ruler', 'ptr', 'i32']],
  },
};

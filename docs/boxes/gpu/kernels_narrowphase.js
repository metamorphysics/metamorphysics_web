// The narrowphase's kernels (primitive_contacts_cuda.cu, sat_cuda.cu, support_contacts_cuda.cu,
// sat_clip_hull_contacts_cuda.cu). See kernels.js.
//
// Ported for convex hull against convex hull (every shape a hull, the floor a big box hull): what
// b4_GpuNarrowPhaseCUDA::computeContacts launches for such pairs with B4_HULL_CONTACT_GJK_SAT, in this order:
//   findSeparatingAxisVertexFaceKernelImpl, findSeparatingAxisEdgeEdgeKernelImpl (apart, within the speculative
//   distance, or overlapping), gjkSeparatedHullKernelImpl (the ones within that distance), findClippingFacesKernelImpl
//   and clipFacesAndFindContactsKernelImpl (the overlapping ones), newContactReductionKernelImpl, filterContactsKernel.
//
// Contacts are appended with atomics, so their order (and the contact index a pair keeps in its w) is the order the
// GPU's threads got there: the replay compares them as records moved by atomics (`moved`, matched by their m_batchIdx,
// the pair's index) and the pairs' indices of them as references to those records (`refs`).
// The arithmetic of the separating axis tests and the clipping is wgsl/narrowphase/fma_math.wgsl's: CUDA's contraction
// into fma made explicit as the CPU engine's build has it, and / and sqrt correctly rounded.

// b4_cuSpeculative's convexBodies (each body's own reach; divide and truncate's)
const specPointers = (argIndex) => [[argIndex, 24, 'convexBodies', 'f32']];

// the arguments every pair kernel of sat_cuda.cu starts with (uniqueEdges and indices: 'skip' where not read)
const hullArgs = (skip = []) => [['pairs', 'ptr', 'vec4<i32>'], ['rigidBodies', 'ptr', 'Body'], ['collidables', 'ptr', 'Collidable'],
  ['convexShapes', 'ptr', 'ConvexPolyhedron'], ['vertices', 'ptr', 'vec4<f32>'], ['uniqueEdges', 'ptr', 'vec4<f32>'],
  ['faces', 'ptr', 'GpuFace'], ['indices', 'ptr', 'i32']].map((a) => (skip.includes(a[0]) ? [a[0], 'skip'] : a));

// Contacts (b4_cuContact4Data, 112 bytes) appended by atomics: matched by m_batchIdx (word 21, the pair's index)
const contacts = (countArg) => ({ moved: 112, countArg, key: 21 });

const satCacheArgs = [['satCache', 'SatCache'], ['satState', 'skip'], ['satPending', 'skip']];

export const NARROWPHASE_KERNELS = {
  // ---- narrowphase/kernels/sat_cuda.cu
  findSeparatingAxisVertexFaceKernelImpl: {
    file: 'narrowphase/findSeparatingAxisVertexFaceKernelImpl.wgsl', block: [64, 1, 1],
    args: [...hullArgs(['uniqueEdges', 'indices']), ['aabbs', 'skip'], ['separatingNormals', 'ptr', 'vec4<f32>'],
      ['hasSeparatingAxis', 'ptr', 'i32'], ['dmins', 'ptr', 'f32'], ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32'],
      ['spec', 'Speculative'], ...satCacheArgs, ['supportIndex', 'skip'], ['numSupportIndices', 'i32'],
      ['gjkAllHulls', 'i32'], ['markSeparatedForGjk', 'i32']],
    embedded: specPointers(14),
  },
  findSeparatingAxisEdgeEdgeKernelImpl: {
    file: 'narrowphase/findSeparatingAxisEdgeEdgeKernelImpl.wgsl', block: [64, 1, 1],
    args: [...hullArgs(['faces', 'indices']), ['aabbs', 'skip'], ['separatingNormals', 'ptr', 'vec4<f32>'],
      ['hasSeparatingAxis', 'ptr', 'i32'], ['dmins', 'ptr', 'f32'], ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32'],
      ['spec', 'Speculative'], ...satCacheArgs, ['markSeparatedForGjk', 'i32']],
    embedded: specPointers(14),
  },
  // ---- narrowphase/kernels/support_contacts_cuda.cu
  gjkSeparatedHullKernelImpl: {
    file: 'narrowphase/gjkSeparatedHullKernelImpl.wgsl', block: [64, 1, 1],
    args: [['workspaces', 'skip'], ['numWorkspaces', 'i32'], ['pairs', 'ptr', 'vec4<i32>'], ['bodies', 'ptr', 'Body'],
      ['collidables', 'ptr', 'Collidable'], ['convexShapes', 'ptr', 'ConvexPolyhedron'], ['vertices', 'ptr', 'vec4<f32>'],
      ['faces', 'ptr', 'GpuFace'], ['indices', 'ptr', 'i32'], ['supportIndex', 'skip'], ['numSupportIndices', 'i32'],
      ['separatingNormals', 'ptr', 'vec4<f32>'], ['hasSeparatingAxis', 'ptr', 'i32'], ['clippingFaces', 'ptr', 'vec4<i32>'],
      ['worldVertsB2', 'ptr', 'vec4<f32>'], ['vertexFaceCapacity', 'i32'], ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32'],
      ['spec', 'Speculative']],
    embedded: specPointers(18),
    compare: { 0: 'skip', 11: 'float', 14: 'float' },
  },
  // ---- narrowphase/kernels/sat_clip_hull_contacts_cuda.cu
  findClippingFacesKernelImpl: {
    file: 'narrowphase/findClippingFacesKernelImpl.wgsl', block: [64, 1, 1],
    args: [...hullArgs(['uniqueEdges']), ['separatingNormals', 'ptr', 'vec4<f32>'], ['hasSeparatingAxis', 'ptr', 'i32'],
      ['clippingFacesOut', 'ptr', 'vec4<i32>'], ['worldVertsA1', 'ptr', 'vec4<f32>'],
      ['worldNormalsA1', 'ptr', 'vec4<f32>'], ['worldVertsB1', 'ptr', 'vec4<f32>'], ['capacityWorldVerts', 'i32'],
      ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32']],
    compare: { 8: 'float', 11: 'float', 12: 'float', 13: 'float' },
  },
  clipFacesAndFindContactsKernelImpl: {
    file: 'narrowphase/clipFacesAndFindContactsKernelImpl.wgsl', block: [64, 1, 1],
    compare: { 0: 'float', 3: 'float', 4: 'float', 5: 'float', 6: 'float' },
    args: [['separatingNormals', 'ptr', 'vec4<f32>'], ['hasSeparatingAxis', 'ptr', 'i32'],
      ['clippingFacesOut', 'ptr', 'vec4<i32>'], ['worldVertsA1', 'ptr', 'vec4<f32>'],
      ['worldNormalsA1', 'ptr', 'vec4<f32>'], ['worldVertsB1', 'ptr', 'vec4<f32>'], ['worldVertsB2', 'ptr', 'vec4<f32>'],
      ['vertexFaceCapacity', 'i32'], ['numPairs', 'i32'], ['debugMode', 'i32'], ['gNumPairs', 'ptr', 'i32']],
    
  },
  newContactReductionKernelImpl: {
    file: 'narrowphase/newContactReductionKernelImpl.wgsl', block: [64, 1, 1],
    args: [['pairs', 'ptr', 'vec4<i32>'], ['rigidBodies', 'ptr', 'Body'], ['separatingNormals', 'ptr', 'vec4<f32>'],
      ['hasSeparatingAxis', 'ptr', 'i32'], ['globalContactsOut', 'ptr', 'Contact4'], ['clippingFaces', 'ptr', 'vec4<i32>'],
      ['worldVertsB2', 'ptr', 'vec4<f32>'], ['nGlobalContactsOut', 'ptr', 'atomic<i32>'], ['vertexFaceCapacity', 'i32'],
      ['contactCapacity', 'i32'], ['numPairs', 'i32'], ['gNumPairs', 'ptr', 'i32']],
    compare: { 0: { refs: { stride: 4, words: [2, 3], target: 4 } }, 4: contacts(7) },
  },
  // ---- rigidbody/kernels/filter_contacts_cuda.cu
  filterContactsKernel: {
    file: 'narrowphase/filterContactsKernel.wgsl', block: [64, 1, 1],
    args: [['capacity', 'i32'], ['contacts', 'ptr', 'Contact4'], ['gNumContacts', 'ptr', 'i32'],
      ['bodyProps', 'ptr', 'BodyProperties'], ['numBodyProps', 'i32'], ['filterPairs', 'skip'], ['numFilterPairs', 'i32'],
      ['sensorOut', 'skip'], ['sensorCountGpu', 'skip'], ['sensorCapacity', 'i32']],
  },
};

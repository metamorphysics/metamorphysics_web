// Divide and truncate's kernels (rigidbody/kernels/dat_kernels_cuda.cu): the convex hulls' DaT with planeAxis, mode
// "project", projector 0, a reach per body and no rotation in the projection. See kernels.js.
//
// The kernels' buffers come in structs of pointers passed by value: bb(...), hulls(...), pairs(...) and planes(...) name
// the ones a kernel binds (kernel.embedded), by their place in the struct. The step's counts (b4's p66: failures and
// gates of the rounds, the largest reach, stats, minT) are one buffer the kernels point at different words of: 'off'
// arguments into `counters`. 64-bit keys (a body's most-crossed plane) are pairs of u32, low word first.
const slot = (names, types) => (argIndex, ...wanted) => wanted.map((w) => {
  const [name, type] = Array.isArray(w) ? w : [w, null];
  const k = names.indexOf(name);
  if (k < 0) throw new Error(name);
  return [argIndex, 8 * k, types[name]?.[0] ?? name, type ?? types[name]?.[1], types[name]?.[2]];
});
const F4 = 'vec4<f32>';
const bb = slot(['pos0', 'quat0', 'bodyT', 'candPos', 'candQuat', 'candVel', 'bodyKey', 'projected', 'lastMotion', 'fallback',
  'fbPos', 'fbQuat', 'radius', 'isoBody', 'bodyWorld', 'worldFailed', 'candAngVel', 'inertias', 'lsSums'], {
  pos0: ['pos0', F4, 'float'], quat0: ['quat0', F4, 'float'], bodyT: ['bodyT', 'f32', 'float'], candPos: ['candPos', F4, 'float'],
  candQuat: ['candQuat', F4, 'float'], candVel: ['candVel', F4, 'float'], bodyKey: ['bodyKey', 'vec2<u32>'],
  projected: ['projected', 'i32'], lastMotion: ['lastMotion', 'f32', 'float'], fallback: ['fallback_', 'i32'],
  fbPos: ['fbPos', F4, 'float'], fbQuat: ['fbQuat', F4, 'float'], radius: ['radius', 'f32', 'float'],
  isoBody: ['isoBody', 'f32', 'float'], worldFailed: ['worldFailed', 'i32'] });
const hulls = slot(['collidables', 'childShapes', 'polyhedra', 'vertices', 'flags', 'faces'], {
  collidables: ['collidables', 'Collidable'], polyhedra: ['polyhedra', 'ConvexPolyhedron'], vertices: ['vertices', F4],
  faces: ['faces', 'GpuFace'] });
const pairs = slot(['body', 'n', 'overlap', 'share'], {
  body: ['pairBody', 'i32'], n: ['pairN', F4, 'float'], overlap: ['overlap', 'f32', 'float'], share: ['share', 'f32', 'float'] });
const planes = slot(['body', 'n', 'limit', 'start', 'end', 'child', 'excess', 'worst'], {
  body: ['planeBody', 'i32'], n: ['planeN', F4, 'float'], limit: ['planeLimit', 'f32', 'float'], start: ['planeStart', 'i32'],
  end: ['planeEnd', 'i32'], excess: ['excess', 'f32', 'float'] });

const block = [128, 1, 1], partial = true;   // (partial: a struct's other pointers are not read, see the WGSL files)
const planeExcessArgs = [['numPlanes', 'i32'], ['planes', 'DatPlaneBuffers'], ['h', 'DatHulls'], ['bb', 'DatBodyBuffers'],
  ['gate', 'off'], ['pairCount', 'skip']];
const excessPointers = (keyType) => [...planes(1, 'body', 'n', 'limit', 'start', 'end', 'excess'), ...hulls(2, 'vertices'),
  ...bb(3, 'candPos', 'candQuat', ['bodyKey', keyType])];
// (iPhone and Chrome's NVIDIA adapter take 44 and 16 storage buffers a kernel: these have at most 15.)

export const DAT_KERNELS = {
  datKeepStart: {
    file: 'dat/datKeepStart.wgsl', block, partial,
    args: [['numBodies', 'i32'], ['bodies', 'ptr', 'Body'], ['bb', 'DatBodyBuffers']],
    embedded: bb(2, 'pos0', 'quat0', 'bodyT'),
  },
  datBodyReach: {
    file: 'dat/datBodyReach.wgsl', block, partial, counters: 'atomic<i32>',
    args: [['numBodies', 'i32'], ['bodies', 'ptr', 'Body'], ['bb', 'DatBodyBuffers'], ['dt', 'f32'], ['gravity', 'f32'],
      ['base', 'f32'], ['maxReach', 'f32'], ['scale', 'f32'], ['reachBodies', 'ptr', 'f32'], ['reachMax', 'off'],
      ['baseBodies', 'skip']],
    embedded: bb(2, 'lastMotion', 'radius'),
  },
  datIsoFromReach: {
    file: 'dat/datIsoFromReach.wgsl', block,
    args: [['numBodies', 'i32'], ['reach', 'ptr', 'f32'], ['perBody', 'i32'], ['scale', 'f32'], ['mask', 'skip'],
      ['isoBody', 'ptr', 'f32']],
  },
  'datTruncatePairs<true>': {
    file: 'dat/datTruncatePairs.wgsl', block, partial,
    args: [['slots', 'i32'], ['gCount', 'ptr', 'i32'], ['contacts', 'ptr', 'Contact4'], ['bodies', 'ptr', 'Body'],
      ['bb', 'DatBodyBuffers'], ['h', 'DatHulls'], ['skin', 'f32'], ['gamma', 'f32'], ['samples', 'i32'],
      ['pairs', 'DatPairBuffers'], ['gate', 'skip']],
    embedded: [...bb(4, 'pos0', 'quat0', ['bodyT', 'atomic<i32>']), ...hulls(5, 'collidables', 'polyhedra', 'vertices', 'faces'),
      ...pairs(9, 'body', 'n', 'overlap', 'share')],
  },
  datStartCandidates: {
    file: 'dat/datStartCandidates.wgsl', block, partial, counters: 'i32',
    args: [['numBodies', 'i32'], ['bodies', 'ptr', 'Body'], ['bb', 'DatBodyBuffers'], ['gate', 'off']],
    embedded: bb(2, 'candPos', 'candQuat', 'candVel', 'bodyKey', 'projected', 'fallback'),
  },
  datPlacePlanes: {
    file: 'dat/datPlacePlanes.wgsl', block, partial, counters: 'i32',
    args: [['slots', 'i32'], ['pairs', 'DatPairBuffers'], ['bodies', 'ptr', 'Body'], ['bb', 'DatBodyBuffers'], ['h', 'DatHulls'],
      ['skin', 'f32'], ['planes', 'DatPlaneBuffers'], ['gate', 'off'], ['count', 'skip']],
    embedded: [...pairs(1, 'body', 'n', 'overlap', 'share'), ...bb(3, 'fallback', 'fbPos', 'fbQuat'), ...hulls(4, 'vertices'),
      ...planes(6, 'body', 'n', 'limit', 'start', 'end')],
    leftOut: [[6, 40]],   // (planes.child: compound children only)
  },
  datPlaneExcess: {
    file: 'dat/datPlaneExcess.wgsl', block, partial, counters: 'i32', args: planeExcessArgs,
    embedded: excessPointers('atomic<u32>'), then: ['datPlaneKey'],
    leftOut: [[1, 56]],   // (planes.worst: the projector with rotation only)
  },
  datPlaneKey: {
    file: 'dat/datPlaneKey.wgsl', block, partial, counters: 'i32', args: planeExcessArgs,
    embedded: [...planes(1, 'body', 'excess'), ...bb(3, ['bodyKey', 'atomic<u32>'])],
  },
  datProjectBodies: {
    file: 'dat/datProjectBodies.wgsl', block, partial, counters: 'i32',
    args: [['numBodies', 'i32'], ['planes', 'DatPlaneBuffers'], ['bodies', 'skip'], ['h', 'DatHulls'], ['bb', 'DatBodyBuffers'],
      ['gate', 'off']],
    embedded: [...planes(1, 'n', 'excess'), ...bb(4, 'candPos', 'candVel', 'bodyKey', 'projected')],
  },
  datMarkFallback: {
    file: 'dat/datMarkFallback.wgsl', block, partial, counters: 'atomic<i32>',
    args: [['numBodies', 'i32'], ['bodies', 'ptr', 'Body'], ['bb', 'DatBodyBuffers'], ['isotropicAll', 'f32'], ['perBody', 'i32'],
      ['failures', 'off'], ['round_', 'i32'], ['last', 'i32'], ['gate', 'off']],
    embedded: bb(2, 'pos0', 'quat0', 'bodyT', 'candPos', 'bodyKey', 'fallback', 'fbPos', 'fbQuat', 'radius', 'isoBody',
      ['worldFailed', 'atomic<i32>']),
  },
  datApplyTruncation: {
    file: 'dat/datApplyTruncation.wgsl', block, partial, counters: 'atomic<i32>',
    args: [['numBodies', 'i32'], ['bodies', 'ptr', 'Body'], ['bb', 'DatBodyBuffers'], ['isotropicAll', 'f32'], ['perBody', 'i32'],
      ['dt', 'f32'], ['everyone', 'i32'], ['failures', 'off'], ['last', 'i32'], ['fromDisplacement', 'i32'], ['stats', 'off'],
      ['minT', 'off'], ['motionHistory', 'i32'], ['perTable', 'i32'], ['gate', 'off']],
    embedded: bb(2, 'pos0', 'quat0', 'bodyT', 'candPos', 'candVel', 'projected', 'lastMotion', 'fallback', 'radius', 'isoBody',
      'worldFailed'),
  },
};

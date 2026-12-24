// Bullet 4's step on WebGPU: the kernels the CUDA engine launches for a scene of boxes, in its order, with counts on the
// device (launches sized by the buffers' capacities). As the CUDA engine keeps a step in a CUDA graph, a step is
// recorded once (pipelines, bind groups with their uniforms, grids) and replayed; the clears between CUDA's kernels are
// a kernel here, so a step - or several - is one compute pass.
//
// The settings are the box example's (bullet4_boxstack.cpp): PGS manifolds with soft contacts, 8 sub-steps, contacts at
// rest 0.5 mm apart, no contact recycling; speculative contacts; GJK for hulls apart and SAT with clipping for hulls
// that overlap (B4_HULL_CONTACT_GJK_SAT); divide and truncate (DaT) with a reach per body, planeAxis, and a skin.
import { KernelLibrary, packParams, pointerMask, dummySlot, isPointer, STRUCTS } from './gpu.js';
import { KERNELS } from './kernels.js';

const f = Math.fround;
const blocks = (n, size = 64) => Math.max(1, Math.ceil(n / size));
const roundUp = (n, to) => Math.ceil(n / to) * to;
const bitsFor = (n) => { let b = 1; while (2 ** b < n) b++; return b; };   // (the values 0 to n - 1)
const BLOCK_SORT_MAX = 8192;   // B4_RADIX_BLOCK_SORT_MAX

// DaT's counts on the device (b4_DatCUDA's counters), one buffer: the word each starts at
const FAILURES = 0, STATS = 8, MIN_T = 13, REACH_MAX = 16, DAT_WORDS = 17;

export const DEFAULTS = {
  dt: 1 / 240, gravity: 9.81, substeps: 8, contactHertz: 240, dampingRatio: 10, linearSlop: 0.005, restOffset: 0.0005,
  speculative: 0.02,   // [m] 0: discrete contacts
  dat: true, skin: 0.002, gamma: 0.85, samples: 16, rounds: 3, passes: 4, maxReach: 0.1,
};

export class Bullet4Gpu {
  // device: a GPUDevice; scene: buildPallets(); lib: a KernelLibrary to share compiled kernels between engines
  static async create(device, scene, settings = {}, lib = null) {
    const engine = new Bullet4Gpu(device, scene, settings, lib || new KernelLibrary(device, KERNELS, new URL('./', import.meta.url)));
    await engine.init();
    return engine;
  }

  constructor(device, scene, settings, lib) {
    this.device = device;
    this.scene = scene;
    this.settings = { ...DEFAULTS, ...settings };
    this.lib = lib;
    this.buffers = {};
    this.ops = null;   // (the list being recorded)
    this.steps = 0;
    this.dragging = false;
  }

  // A storage buffer, initialized from `data` if given.
  buffer(name, bytes, data = null) {
    const size = Math.max(256, Math.ceil(bytes / 16) * 16);
    const b = this.device.createBuffer({ size, label: name,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.buffers[name] = b;
    if (data) this.write(name, data);
    return b;
  }
  write(name, data, offset = 0) {
    this.device.queue.writeBuffer(this.buffers[name], offset, data.buffer, data.byteOffset, data.byteLength);
  }
  destroy() {
    for (const b of Object.values(this.buffers)) b.destroy();
    for (const u of this.uniforms || []) u.destroy();
    this.buffers = {};
  }

  async init() {
    const s = this.scene, n = s.numBodies;
    this.uniforms = [];
    this.numBodies = n;
    this.numSmall = s.smallMapping.length;
    this.numLarge = s.largeMapping.length;
    if (this.numSmall > BLOCK_SORT_MAX) throw new Error(`more than ${BLOCK_SORT_MAX} boxes: the broadphase sorts in one block`);
    const P = this.pairCapacity = s.pairCapacity, N = this.contactCapacity = s.contactCapacity;

    // bodies and shapes (b4_GpuNarrowPhaseCUDA)
    this.buffer('bodies', n * 80, s.bodies);
    this.buffer('inertias', n * 96, s.inertias);
    this.buffer('bodyProps', n * 64, s.bodyProps);
    this.buffer('collidables', s.collidables.byteLength, s.collidables);
    this.buffer('localAabbs', s.localAabbs.byteLength, s.localAabbs);
    this.buffer('convexPolyhedra', s.convexPolyhedra.byteLength, s.convexPolyhedra);
    this.buffer('vertices', s.vertices.byteLength, s.vertices);
    this.buffer('uniqueEdges', s.uniqueEdges.byteLength, s.uniqueEdges);
    this.buffer('faces', s.faces.byteLength, s.faces);
    this.buffer('indices', s.indices.byteLength, s.indices);

    // the SAP broadphase (b4_GpuSapBroadphaseCUDA)
    this.buffer('allAabbs', n * 32, s.allAabbs);
    this.buffer('smallAabbsMapping', this.numSmall * 4, s.smallMapping);
    this.buffer('largeAabbsMapping', this.numLarge * 4, s.largeMapping);
    this.buffer('sum', this.numSmall * 16);
    this.buffer('sum2', this.numSmall * 16);
    this.reduceBlocks = blocks(this.numSmall);
    this.buffer('variancePartials', this.reduceBlocks * 16);
    this.buffer('variancePartials2', this.reduceBlocks * 16);
    this.buffer('varianceTotal', 16);
    this.buffer('varianceTotal2', 16);
    this.buffer('bestAxis', 4);
    this.buffer('smallSortData', this.numSmall * 8);
    this.buffer('smallSortedAabbs', this.numSmall * 32);
    this.buffer('sortScratch', BLOCK_SORT_MAX * 8);
    this.buffer('pairs', P * 16);
    this.buffer('pairCount', 4);    // (as counted: past the capacity when pairs were lost)
    this.buffer('numPairs', 4);     // (clamped to it)

    // the narrowphase, per pair
    const vf = this.vertexFaceCapacity = 8;   // twice the largest face's vertices
    this.buffer('separatingNormals', P * 16);
    this.buffer('hasSeparatingAxis', P * 4);
    this.buffer('dmins', P * 4);
    this.buffer('clippingFaces', P * 16);
    this.buffer('worldNormalsA1', P * 16);
    this.buffer('worldVertsA1', vf * P * 16);
    this.buffer('worldVertsB1', vf * P * 16);
    this.buffer('worldVertsB2', vf * P * 16);
    this.buffer('contacts', N * 112);
    this.buffer('contactCountRaw', 4);
    this.buffer('contactCount', 4);

    // the contacts' determinism sort and the batching (b4_GpuPgsContactSolverCUDA)
    this.buffer('contactsCopy', N * 112);
    for (const k of ['determinismKeys0', 'determinismKeys1', 'determinismTempKeys']) this.buffer(k, N * 8);
    for (const k of ['determinismValues0', 'determinismValues1', 'determinismTempValues']) this.buffer(k, N * 4);
    this.buffer('determinismHistogram', 64 * Math.ceil(N / 1024));
    this.cellSortSize = roundUp(N, 512);
    this.buffer('cellSortData', this.cellSortSize * 8);
    this.buffer('cellSortWork', this.cellSortSize * 8);
    this.buffer('cellSortHistogram', 16 * 120 * 4);
    const cells = this.numCells = s.solverGrid[0] * s.solverGrid[1];
    this.buffer('cellLower', (cells + 1) * 4);
    this.buffer('cellUpper', (cells + 1) * 4);
    this.buffer('cellCounts', cells * 4);
    this.buffer('cellOffsets', cells * 4);
    this.buffer('cellScanWork', (Math.ceil(cells / 256) + 1) * 4);
    this.buffer('contactBuffer2', N * 112);   // the batched contacts the solver reads
    this.buffer('batchScratch', N * 112);
    this.buffer('batchWork', N * 16);
    this.buffer('batchSizes', cells * 4);

    // the PGS manifold solver: two sets of warm start data, the step before's and this one's, in turn
    this.buffer('bodyStates', n * 64);
    this.buffer('bodyMasses', n * 112);
    this.buffer('constraints', N * 384);
    for (const set of [0, 1]) {
      this.buffer(`warmContacts${set}`, N * 240);
      this.buffer(`warmKeys${set}`, N * 8);
      this.buffer(`warmImpulses${set}`, N * 32);
    }
    this.buffer('numPrevWarm', 4);
    for (const k of ['warmRefKeys0', 'warmRefKeys1', 'warmRefKeysTemp', 'warmRefs0', 'warmRefs1', 'warmRefsTemp']) this.buffer(k, 2 * N * 4);
    this.buffer('warmHistogram', 64 * Math.ceil(2 * N / 1024));
    this.buffer('warmRanges', n * 8);

    // divide and truncate (b4_DatCUDA)
    for (const k of ['pos0', 'quat0', 'candPos', 'candQuat', 'candVel', 'fbPos', 'fbQuat']) this.buffer(k, n * 16);
    for (const k of ['bodyT', 'lastMotion', 'fallback', 'projected', 'isoBody', 'reachBodies']) this.buffer(k, n * 4);
    this.buffer('radius', n * 4, s.radius);
    this.buffer('bodyKey', n * 8);
    this.buffer('worldFailed', 4);
    const counters = new Int32Array(DAT_WORDS);
    new Float32Array(counters.buffer)[MIN_T] = 1;
    this.buffer('datCounters', 4 * DAT_WORDS, counters);
    this.buffer('pairBody', N * 32);
    this.buffer('pairN', N * 16);
    this.buffer('overlap', N * 4);
    this.buffer('share', N * 4);
    for (const k of ['planeBody', 'planeLimit', 'planeStart', 'planeEnd', 'planeExcess']) this.buffer(k, 2 * N * 4);
    this.buffer('planeN', 2 * N * 16);

    // the demo's: the dragged box, and the ruler
    this.buffer('drag', 48);
    this.buffer('ruler', 64, new Int32Array([-2147483647, -2147483647, -2147483647, -2147483647]));

    // the step, for even and odd steps (which set of warm start data is the step before's)
    const names = new Set();
    const wanted = this.stepKernels = [];
    for (const parity of [0, 1]) {
      this.ops = wanted[parity] = [];
      this.recordStep(1 - parity, parity);
      this.ops.forEach((op) => names.add(op.name));
    }
    await Promise.all([...names].map((name) => this.lib.get(name)));
    this.recorded = wanted.map((ops) => ops.map((op) => this.bind(op)));
  }

  // A launch: args in the CUDA kernel's order - a buffer's name (or null) for a pointer, a word offset for one into
  // DaT's counts ('off'), the fields by name for a struct (its pointers by their buffers' names), else a value.
  launch(name, grid, args, more = {}) { this.ops.push({ name, grid: Array.isArray(grid) ? grid : [grid, 1, 1], args, ...more }); }

  // Its pipeline and bind group.
  bind({ name, grid, args, extra = [], when = null }) {
    const compiled = this.lib.compiled.get(name), kernel = compiled.kernel;
    if (args.length !== kernel.args.length) throw new Error(`${name}: ${args.length} arguments, ${kernel.args.length} expected`);
    const named = (b, what) => {
      if (!this.buffers[b]) throw new Error(`${name}: no buffer ${b} for ${what}`);
      return { buffer: this.buffers[b] };
    };
    const offsets = {};
    kernel.args.forEach(([, type], i) => { if (type === 'off' && args[i] !== null) offsets[i] = args[i]; });
    const mask = pointerMask(kernel, (i) => args[i] === null);
    const values = args.map((a, i) => (isPointer(kernel.args[i][1]) ? null : a));
    const params = packParams(kernel, values, mask, grid, offsets);
    const uniform = this.device.createBuffer({ size: params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: name });
    this.uniforms.push(uniform);
    this.device.queue.writeBuffer(uniform, 0, params);
    const entries = [{ binding: 0, resource: { buffer: uniform } }];
    let nulls = 0;
    const none = () => dummySlot(this.lib.dummy, nulls++);
    kernel.args.forEach(([argName, type], i) => {
      if (type === 'ptr') entries.push({ binding: i + 1, resource: args[i] === null ? none() : named(args[i], argName) });
    });
    (kernel.extra || []).forEach(([what], j) => entries.push({ binding: 100 + j, resource: named(extra[j], what) }));
    (kernel.embedded || []).forEach(([argIndex, at, what], k) => {
      const field = fieldAt(kernel.args[argIndex][1], at), b = args[argIndex][field];
      entries.push({ binding: 200 + k, resource: b ? named(b, `${what} (${field})`) : none() });
    });
    if (kernel.counters) entries.push({ binding: 150, resource: named('datCounters', 'counters') });
    const bindGroup = this.device.createBindGroup({ layout: compiled.bindGroupLayout, entries, label: name });
    return { name, pipeline: compiled.pipeline, bindGroup, grid, when };
  }

  // ---- the step (b4_GpuRigidBodyPipelineCUDA::stepSimulation, with b4_DatCUDA around it) -------------------------------
  recordStep(prev, next) {
    const n = this.numBodies, s = this.settings;
    this.launch('stepStartKernel', blocks(n), [n, 'contactCount', 'numPrevWarm', 'pairCount', 'contactCountRaw', 'worldFailed',
      'datCounters', 'warmRanges', 'fallback', 'ruler']);
    if (s.dat) this.recordReach();
    this.recordBroadphase();
    this.recordNarrowphase();
    this.recordDeterminismSort();
    this.recordBatches();
    this.recordSolve(prev, next);
    if (s.dat) this.recordTruncate();
    this.launch('rulerKernel', blocks(this.pairCapacity), ['pairs', 'numPairs', 'bodies', 'localAabbs', 'bodyProps', 'ruler', this.pairCapacity]);
    this.launch('stepEndKernel', 1, ['pairCount', 'contactCountRaw', 'ruler']);
  }

  // b4_cuSpeculative: with DaT each body's own reach
  speculative(more = {}) {
    const s = this.settings;
    return { convex: s.speculative, sphere: s.speculative ? 0.05 : 0, convexBodies: s.dat ? 'reachBodies' : null, ...more };
  }

  // b4_DatCUDA::keepStart, autoReachBodies
  recordReach() {
    const n = this.numBodies, s = this.settings, bb = this.datBodies();
    this.launch('datKeepStart', blocks(n, 128), [n, 'bodies', bb]);
    this.launch('datBodyReach', blocks(n, 128), [n, 'bodies', bb, s.dt, s.gravity, s.speculative, s.maxReach, f(2.5 / f(s.gamma)),
      'reachBodies', REACH_MAX, null]);
  }

  // setupGpuAabbsFull, b4_GpuSapBroadphaseCUDA::calculateOverlappingPairs
  recordBroadphase() {
    const n = this.numSmall, P = this.pairCapacity;
    this.launch('initializeGpuAabbsFullKernel', blocks(this.numBodies),
      [this.numBodies, 'bodies', 'collidables', 'localAabbs', 'allAabbs', this.speculative()]);
    // the axis of the largest variance of the small AABBs' centres
    this.launch('prepareSumVarianceKernelImpl', blocks(n), ['allAabbs', 'smallAabbsMapping', 'sum', 'sum2', n]);
    this.launch('reduceVarianceSumsStage1Kernel', this.reduceBlocks, ['sum', 'sum2', n, 'variancePartials', 'variancePartials2']);
    // (the C++ reduces the partials in place; WebGPU binds no buffer twice for writing in a launch)
    this.launch('reduceVarianceSumsStage1Kernel', 1, ['variancePartials', 'variancePartials2', this.reduceBlocks, 'varianceTotal', 'varianceTotal2']);
    this.launch('selectBestVarianceAxisKernelImpl', 1, ['varianceTotal', 'varianceTotal2', n, 'bestAxis']);
    // the small AABBs sorted by their minimum along it
    this.launch('flipFloatKernelImpl', blocks(n), ['allAabbs', 'smallAabbsMapping', 'smallSortData', n, 0, 'bestAxis']);
    this.launch('blockSortDataKernel', 1, ['smallSortData', n, null, 32, 0x7fffffff], { extra: ['sortScratch'] });
    this.launch('scatterKernelImpl', blocks(n), ['allAabbs', 'smallAabbsMapping', 'smallSortData', 'smallSortedAabbs', n]);
    // the pairs: the large AABBs (the floor, the pallets) against every small one, then the sweep
    this.launch('computePairsKernelTwoArraysImpl', [Math.ceil(this.numLarge / 4), blocks(n), 1],
      ['allAabbs', 'largeAabbsMapping', 'smallAabbsMapping', 'pairs', 'pairCount', this.numLarge, n, 0, P, 'bestAxis', null]);
    this.launch('computePairsKernelLocalSharedMemoryImpl', blocks(n), ['smallSortedAabbs', 'pairs', 'pairCount', n, 0, P, 'bestAxis', null]);
    this.launch('clampCountKernel', 1, ['pairCount', P, 'numPairs', false]);
    this.launch('clearOverlappingPairsKernelImpl', blocks(P), ['pairs', P, 'numPairs']);
  }

  // b4_GpuNarrowPhaseCUDA::computeContacts for convex hulls with B4_HULL_CONTACT_GJK_SAT
  recordNarrowphase() {
    const P = this.pairCapacity, N = this.contactCapacity, vf = this.vertexFaceCapacity, grid = blocks(P);
    const spec = this.speculative(), gjk = this.settings.speculative ? 1 : 0;
    const hull = ['pairs', 'bodies', 'collidables', 'convexPolyhedra', 'vertices', 'uniqueEdges', 'faces', 'indices'];
    this.launch('findSeparatingAxisVertexFaceKernelImpl', grid, [...hull, 'allAabbs', 'separatingNormals', 'hasSeparatingAxis', 'dmins',
      P, 'numPairs', spec, {}, null, null, null, 0, 0, gjk]);
    this.launch('findSeparatingAxisEdgeEdgeKernelImpl', grid, [...hull, 'allAabbs', 'separatingNormals', 'hasSeparatingAxis', 'dmins',
      P, 'numPairs', spec, {}, null, null, gjk]);
    if (gjk) this.launch('gjkSeparatedHullKernelImpl', grid, [null, P, 'pairs', 'bodies', 'collidables', 'convexPolyhedra', 'vertices', 'faces',
      'indices', null, 0, 'separatingNormals', 'hasSeparatingAxis', 'clippingFaces', 'worldVertsB2', vf, P, 'numPairs', spec]);
    this.launch('findClippingFacesKernelImpl', grid, [...hull, 'separatingNormals', 'hasSeparatingAxis', 'clippingFaces', 'worldVertsA1',
      'worldNormalsA1', 'worldVertsB1', vf, P, 'numPairs']);
    this.launch('clipFacesAndFindContactsKernelImpl', grid, ['separatingNormals', 'hasSeparatingAxis', 'clippingFaces', 'worldVertsA1',
      'worldNormalsA1', 'worldVertsB1', 'worldVertsB2', vf, P, 0, 'numPairs']);
    this.launch('newContactReductionKernelImpl', grid, ['pairs', 'bodies', 'separatingNormals', 'hasSeparatingAxis', 'contacts',
      'clippingFaces', 'worldVertsB2', 'contactCountRaw', vf, N, P, 'numPairs']);
    this.launch('clampCountKernel', 1, ['contactCountRaw', N, 'contactCount', false]);
    // the contacts of boxes not released yet lose their points
    this.launch('filterContactsKernel', blocks(N), [N, 'contacts', 'contactCount', 'bodyProps', this.numBodies, null, 0, null, null, 0]);
  }

  // A stable radix sort of n keys' low `bits` bits, from (k0, v0) to (k1, v1), over a third pair: count, scan and scatter
  // per 4 bits (cub::DeviceRadixSort::SortPairs of the CUDA engine).
  recordSort(kernels, n, bits, k0, v0, k1, v1, kTemp, vTemp, histogram, count) {
    const passes = Math.ceil(bits / 4), tiles = Math.ceil(n / 1024);
    let inK = k0, inV = v0;
    for (let p = 0; p < passes; p++) {
      const last = p === passes - 1, pad = last && p > 0, toOut = (passes - 1 - p) % 2 === 0;
      const outK = toOut ? k1 : kTemp, outV = toOut ? v1 : vTemp;
      this.launch(`${kernels}CountKernel`, tiles, [inK, histogram, n, 4 * p, bits, count]);
      this.launch('determinismSortScanKernel', 1, [histogram, n]);
      this.launch(`${kernels}ScatterKernel`, tiles, [inK, inV, histogram, outK, outV, pad ? k0 : null, pad ? v0 : null, n, 4 * p, bits, last ? 1 : 0, count]);
      inK = outK; inV = outV;
    }
  }

  // sortContactsForDeterminism: the contacts in an order that does not depend on the order the narrowphase's threads
  // appended them in (by their bodies)
  recordDeterminismSort() {
    const N = this.contactCapacity, count = 'contactCount', bodyBits = bitsFor(2 * this.numBodies);
    this.launch('copyConstraintKernelImpl', blocks(N), ['contacts', 'contactsCopy', [N, 0, 0, 0], count]);
    this.launch('determinismKeysKernel', blocks(N, 256),
      ['contactsCopy', 'determinismKeys0', 'determinismValues0', null, N, this.numBodies, bodyBits, 0, count]);
    this.recordSort('determinismSort', N, 2 * bodyBits, 'determinismKeys0', 'determinismValues0', 'determinismKeys1', 'determinismValues1',
      'determinismTempKeys', 'determinismTempValues', 'determinismHistogram', count);
    this.launch('reorderContactsKernel', blocks(N, 256), ['contactsCopy', 'contacts', 'determinismValues1', N, count]);
  }

  // batchContacts: the contacts sorted into the solver grid's cells, and each cell's into batches that share no
  // dynamic body. The grid is one layer of cells here (every body in layer 0), a cell a pallet wide or wider.
  recordBatches() {
    const N = this.contactCapacity, S = this.cellSortSize, count = 'contactCount', cells = this.numCells;
    const [gx, gy] = this.scene.solverGrid, sortBits = roundUp(bitsFor(cells + 1), 4);
    this.launch('stampSlotsKernel', blocks(N), [N, 'contacts', count]);
    this.launch('setSortDataKernelImpl', S / 64, ['contacts', 'bodies', 'cellSortData', N, f(1 / this.scene.solverCell), [gx, gy, 1, 0], 0, count, null, 0]);
    if (S <= BLOCK_SORT_MAX) {
      this.launch('blockSortDataKernel', 1, ['cellSortData', S, count, sortBits, 0x7fffffff], { extra: ['sortScratch'] });
    } else {
      this.launch('padSortDataKernel', 1, ['cellSortData', count, S]);
      let src = 'cellSortData', dst = 'cellSortWork';
      // (an even number of passes: the result is in cellSortData)
      for (let startBit = 0; startBit < roundUp(sortBits, 8); startBit += 4) {
        const cb = [S, 120, startBit, 0];
        this.launch('streamCountSortDataKernel', 120, [src, 'cellSortHistogram', cb, count, -1]);
        this.launch('prefixScanKernel', 1, ['cellSortHistogram', cb, null, -1]);
        this.launch('sortAndScatterSortDataKernel', 120, [src, 'cellSortHistogram', dst, cb, count, -1]);
        [src, dst] = [dst, src];
      }
    }
    // each cell's first and last contact, and their count
    this.launch('fillUnsignedIntKernel', blocks(cells), ['cellLower', cells, 0, 0]);
    this.launch('fillUnsignedIntKernel', blocks(cells), ['cellUpper', cells, 0, 0]);
    this.launch('searchSortDataLowerKernel', blocks(N), ['cellSortData', 'cellLower', N, cells, count]);
    this.launch('searchSortDataUpperKernel', blocks(N), ['cellSortData', 'cellUpper', N, cells, count]);
    this.launch('subtractKernel', blocks(cells), ['cellUpper', 'cellLower', 'cellCounts', N, cells]);
    // b4_PrefixScanCUDA::execute: the cells' offsets
    const scanBlocks = Math.ceil(cells / 256);
    const scb = [cells, scanBlocks, scanBlocks > 1 ? 2 ** bitsFor(scanBlocks) : 1, 0];
    this.launch('localScanKernel', scanBlocks, ['cellOffsets', 'cellCounts', 'cellScanWork', scb]);
    this.launch('topLevelScanKernel', 1, ['cellScanWork', scb]);
    if (scanBlocks > 1) this.launch('addOffsetKernel', scanBlocks - 1, ['cellOffsets', 'cellScanWork', scb]);
    // the contacts in their cells' order, then each cell's batches
    this.launch('reorderContactKernelImpl', blocks(N), ['contacts', 'contactBuffer2', 'cellSortData', [N, 0, 0, 0], count]);
    this.launch('copyConstraintKernelImpl', blocks(N), ['contactBuffer2', 'contacts', [N, 0, 0, 0], count]);
    this.launch('createBatchesFastImpl', cells,
      ['contactBuffer2', 'batchScratch', 'batchWork', 'cellCounts', 'cellOffsets', 'batchSizes', 0, 0]);
  }

  // b4_cuda::pgsmanifold::Params, as b4_GpuPgsContactSolverCUDA computes them, in float arithmetic
  pgsParams() {
    const s = this.settings, dt = f(s.dt);
    const h = f(dt / s.substeps), invDt = f(1 / dt), invH = f(s.substeps * invDt);
    // Box2D's b2MakeSoft(hertz, zeta, h)
    const makeSoft = (hz, zeta) => {
      const omega = f(f(2 * f(3.14159265359)) * hz);
      const a1 = f(f(2 * zeta) + f(h * omega));
      const a2 = f(f(h * omega) * a1);
      const a3 = f(1 / f(1 + a2));
      return { biasRate: f(omega / a1), massScale: f(a2 * a3), impulseScale: a3, pad: 0 };
    };
    const hertz = Math.min(s.contactHertz, f(0.125 * invH));
    const soft = (prefix, v) => Object.fromEntries(Object.entries(v).map(([k, x]) => [`${prefix}_${k}`, x]));
    const cos2 = (deg) => f(Math.cos(deg * Math.PI / 180) ** 2);
    return {
      h, invH, dt, invDt,
      ...soft('contactSoftness', makeSoft(hertz, s.dampingRatio)), ...soft('staticSoftness', makeSoft(f(2 * hertz), 0.5 * s.dampingRatio)),
      contactSpeed: 3, maxLinearSpeed: 400, maxAngularSpeed: f(f(0.25 * f(Math.PI)) * invDt),
      linearDamping: 0, angularDamping: 0, restitutionThreshold: 1, warmStartScale: 1,
      warmStartTolerance2: f(f(0.05) * f(0.05)), speculativeDistance: f(4 * f(s.linearSlop)),
      enableGyroscopic: 1, twistFriction: 1, restOffset: f(s.restOffset),
      recycleAngularDistance: cos2(5), recycleAngularDistanceMulti: cos2(1.5), anchorMaxSlip: f(0.02), anchorMaxTwist: 0.25,
      bodyProps: 'bodyProps', gravity: [0, 0, f(-s.gravity), 0],
    };
  }

  // solveManifoldStep: the bodies and the constraints prepared (warm started from the step before's set `prev`, into
  // `next`); per sub-step the velocities integrated with the warm start, the push pass, the positions, the relax pass;
  // then the impulses kept for the next step, and the bodies moved. A pass launches the grid's 4 colours of layer 0.
  recordSolve(prev, next) {
    const N = this.contactCapacity, n = this.numBodies, count = 'contactCount', p = this.pgsParams();
    this.launch('prepareBodiesKernel', blocks(n), [n, 'bodies', 'inertias', 'bodyStates', 'bodyMasses', 'localAabbs', null, null, 'bodyProps']);
    this.launch('prepareContactsKernel', blocks(N), [N, 'contactBuffer2', 'bodies', 'bodyStates', 'bodyMasses', 'constraints',
      `warmContacts${prev}`, `warmKeys${prev}`, null, `warmImpulses${prev}`, N, `warmContacts${next}`, `warmKeys${next}`, 1, p, count, 'numPrevWarm']);
    // each body's manifolds, for the warm start: (body, 2 x constraint + side) sorted by the body, those of static
    // bodies last
    this.launch('warmRefKeysKernel', blocks(N), [N, 'constraints', count, 'bodyMasses', n, 'warmRefKeys0', 'warmRefs0']);
    this.recordSort('warmSort', 2 * N, bitsFor(n + 1), 'warmRefKeys0', 'warmRefs0', 'warmRefKeys1', 'warmRefs1', 'warmRefKeysTemp', 'warmRefsTemp',
      'warmHistogram', null);
    this.launch('warmRangesKernel', blocks(2 * N), [2 * N, 'warmRefKeys1', n, 'warmRanges']);

    const solve = ['bodyMasses', 'bodyStates', 'constraints', 'cellCounts', 'cellOffsets', 'batchSizes'];
    const [gx, gy] = this.scene.solverGrid, grid = [gx, gy, 2, 0], groups = (gx / 2) * (gy / 2);
    const pass = (name) => { for (let colour = 0; colour < 4; colour++) this.launch(`solvePassKernel<${name}>`, groups, [...solve, colour, grid, p]); };
    for (let k = 0; k < this.settings.substeps; k++) {
      this.launch('integrateVelocitiesWarmKernel', blocks(n), [n, 'bodies', 'bodyMasses', 'bodyStates', p, 'constraints', 'warmRefs1', 'warmRanges']);
      this.launch('dragKernel', 1, ['bodies', 'bodyStates', 'drag', p.h], { when: 'dragging' });
      pass('PASS_PUSH');
      this.launch('integratePositionsKernel', blocks(n), [n, 'bodyMasses', 'bodyStates', p, null, null]);
      pass('PASS_RELAX');
    }
    this.launch('storeImpulsesKernel', blocks(N), [N, 'constraints', 'contactBuffer2', `warmImpulses${next}`, null, 1, count, null, null, null, f(0.02), 0.25]);
    this.launch('finalizeBodiesKernel', blocks(n), [n, 'bodies', 'bodyStates', null, null, 'bodyProps']);
  }

  // DaT's buffers, by the CUDA structs' members (BodyBuffers, Hulls, PairBuffers, PlaneBuffers)
  datBodies() {
    return Object.fromEntries(['pos0', 'quat0', 'bodyT', 'candPos', 'candQuat', 'candVel', 'bodyKey', 'projected', 'lastMotion', 'fallback',
      'fbPos', 'fbQuat', 'radius', 'isoBody', 'worldFailed'].map((k) => [k, k]));
  }

  // b4_DatCUDA::afterStep, mode "project": the pairs' planes, up to `rounds` rounds of projecting the bodies out of the
  // planes they cross (a round after the first only where the one before left bodies falling back), and the result
  recordTruncate() {
    const n = this.numBodies, N = this.contactCapacity, s = this.settings, bb = this.datBodies(), perBody = blocks(n, 128);
    const hulls = { collidables: 'collidables', polyhedra: 'convexPolyhedra', vertices: 'vertices', faces: 'faces' };
    const pairs = { body: 'pairBody', n: 'pairN', overlap: 'overlap', share: 'share' };
    const planes = { body: 'planeBody', n: 'planeN', limit: 'planeLimit', start: 'planeStart', end: 'planeEnd', excess: 'planeExcess' };
    this.launch('datIsoFromReach', perBody, [n, 'reachBodies', 1, f(0.5 * f(s.gamma)), null, 'isoBody']);
    this.launch('datTruncatePairs<true>', blocks(N, 128),
      [N, 'contactCount', 'contacts', 'bodies', bb, hulls, f(s.skin), f(s.gamma), s.samples, pairs, null]);
    for (let r = 0; r < s.rounds; r++) {
      const gate = r === 0 ? null : FAILURES + r - 1;
      const excess = () => {
        const args = [2 * N, planes, hulls, bb, gate, null];
        this.launch('datPlaneExcess', blocks(2 * N, 128), args);
        this.launch('datPlaneKey', blocks(2 * N, 128), args);
      };
      this.launch('datStartCandidates', perBody, [n, 'bodies', bb, gate]);
      this.launch('datPlacePlanes', blocks(N, 128), [N, pairs, 'bodies', bb, hulls, f(s.skin), planes, gate, null]);
      for (let k = 0; k < s.passes; k++) {
        excess();
        this.launch('datProjectBodies', perBody, [n, planes, 'bodies', hulls, bb, gate]);
      }
      excess();
      this.launch('datMarkFallback', perBody, [n, 'bodies', bb, 0, 1, FAILURES, r, s.rounds - 1, gate]);
    }
    this.launch('datApplyTruncation', perBody, [n, 'bodies', bb, 0, 1, f(s.dt), 0, FAILURES, s.rounds - 1, 0, STATS, MIN_T, 1, 1, null]);
  }

  // Encodes `count` steps into a compute pass.
  encode(pass, count = 1) {
    let pipeline = null;
    for (let k = 0; k < count; k++) {
      for (const op of this.recorded[this.steps % 2]) {
        if (op.when && !this[op.when]) continue;
        if (op.pipeline !== pipeline) pass.setPipeline(pipeline = op.pipeline);
        pass.setBindGroup(0, op.bindGroup);
        pass.dispatchWorkgroups(op.grid[0], op.grid[1], op.grid[2]);
      }
      this.steps++;
    }
  }
  step(count = 1) {
    const encoder = this.device.createCommandEncoder(), pass = encoder.beginComputePass();
    this.encode(pass, count);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  // Box k of a pallet (its body's flags): held where it is (disabled), or released.
  setEnabled(body, enabled) { this.write('bodyProps', new Uint32Array([enabled ? 0 : 4]), body * 64 + 40); }

  // The dragged box: grip, the point it is held at in its frame; its rotation is locked while it is.
  startDrag(body, grip, mass) {
    this.dragBody = body;
    this.write('bodyProps', new Uint32Array([7]), body * 64 + 44);   // (allowedDofs: the translations)
    this.write('drag', new Float32Array([...grip, 0, body, Math.min(80, 250 / mass), Math.min(80, 100 / mass), 10]), 16);
  }
  drag(target) {
    if (!this.dragBody) return;
    this.write('drag', new Float32Array([...target, 0]), 0);
    this.dragging = true;
  }
  endDrag() {
    if (!this.dragBody) return;
    this.write('bodyProps', new Uint32Array([63]), this.dragBody * 64 + 44);
    this.write('drag', new Float32Array(1), 32);
    this.dragBody = 0;
    this.dragging = false;
  }

  // Buffers' bytes ([name, bytes, offset]...), in one trip.
  async read(...wanted) {
    const total = wanted.reduce((sum, [, bytes]) => sum + bytes, 0);
    const back = this.device.createBuffer({ size: total, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    let at = 0;
    for (const [name, bytes, offset = 0] of wanted) { encoder.copyBufferToBuffer(this.buffers[name], offset, back, at, bytes); at += bytes; }
    this.device.queue.submit([encoder.finish()]);
    await back.mapAsync(GPUMapMode.READ);
    const all = back.getMappedRange().slice(0);
    back.destroy();
    at = 0;
    return wanted.map(([, bytes]) => { at += bytes; return all.slice(at - bytes, at); });
  }
}

// The member of a struct of 8-byte pointers and 4-byte values that starts at byte `at` (as gpu.js lays it out).
function fieldAt(type, at) {
  let off = 0;
  for (const [name, t] of STRUCTS[type].fields) {
    const size = t === 'ptr64' ? 8 : t === 'float4' ? 16 : 4;
    off = roundUp(off, size);
    if (off === at) return name;
    off += size;
  }
  throw new Error(`${type}: nothing at byte ${at}`);
}

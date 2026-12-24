// The WebGPU kernels, each defined by its CUDA kernel's arguments in order (see gpu.js): [name, type] for a value,
// [name, 'ptr', WGSL element type] for a pointer. `block`: CUDA's block size, which the WGSL file's @workgroup_size
// has (checked against a capture's launch), unless `workgroup` says otherwise (a kernel written for another size,
// launched with the same grid). `extra`: buffers beyond CUDA's arguments, [name, element type, bytes(launch)].
// `compare` (for the replay test): how to compare an argument's buffer after the launch when not word for word -
// 'set' (records in any order: pairs appended by atomics), 'xyz' (float4s whose w CUDA leaves undefined).
import { STRUCTS } from './gpu.js';
import { BROADPHASE_KERNELS } from './kernels_broadphase.js';
import { NARROWPHASE_KERNELS } from './kernels_narrowphase.js';
import { SOLVER_SETUP_KERNELS } from './kernels_solver_setup.js';
import { PGS_KERNELS } from './kernels_pgs.js';
import { DAT_KERNELS } from './kernels_dat.js';
import { DEMO_KERNELS } from './kernels_demo.js';

const pointers = (...names) => names.map((n) => [n, 'ptr64']);

Object.assign(STRUCTS, {
  // b4_cuSpeculative (shared/b4_Collidable.h)
  Speculative: { size: 40, align: 8, fields: [['convex', 'f32'], ['sphere', 'f32'], ['maxSpeculativePairs', 'i32'],
    ['convexGpu', 'ptr64'], ['convexBodies', 'ptr64'], ['oneSidedMeshes', 'i32'], ['pad', 'i32']] },
  // the SAT cache (capacity 0 here: nothing of it is read)
  SatCache: { size: 72, align: 8, fields: Array.from({ length: 18 }, (_, k) => [`w${k}`, 'u32']) },
  // the divide and truncate structs (b4_DatKernels): pointers only
  DatBodyBuffers: { size: 152, align: 8, fields: pointers('pos0', 'quat0', 'bodyT', 'candPos', 'candQuat', 'candVel',
    'bodyKey', 'projected', 'lastMotion', 'fallback', 'fbPos', 'fbQuat', 'radius', 'isoBody', 'bodyWorld', 'worldFailed',
    'candAngVel', 'inertias', 'lsSums') },
  DatHulls: { size: 48, align: 8, fields: pointers('collidables', 'childShapes', 'polyhedra', 'vertices', 'flags', 'faces') },
  DatPairBuffers: { size: 32, align: 8, fields: pointers('body', 'n', 'overlap', 'share') },
  DatPlaneBuffers: { size: 64, align: 8, fields: pointers('body', 'n', 'limit', 'start', 'end', 'child', 'excess', 'worst') },
});

export const KERNELS = { ...BROADPHASE_KERNELS, ...NARROWPHASE_KERNELS, ...SOLVER_SETUP_KERNELS, ...PGS_KERNELS, ...DAT_KERNELS, ...DEMO_KERNELS };

// The kernel a capture's launch name stands for ('solvePassKernel<PASS_PUSH>' stays as it is; a template's
// decltype noise is dropped).
export function kernelForLaunch(name) {
  if (KERNELS[name]) return name;
  const base = name.replace(/<(decltype|false).*$/, '');
  return KERNELS[base] ? base : null;
}

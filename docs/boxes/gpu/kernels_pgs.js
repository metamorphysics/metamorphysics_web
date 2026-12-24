// The PGS manifold solver's kernels (pgs_manifold_kernels_cuda.cu). See kernels.js.
// The WGSL structs (BodyState, BodyMass, ContactConstraint, WarmContact, WarmImpulse) are in wgsl/pgs/pgs_common.wgsl.
import { STRUCTS } from './gpu.js';

const softness = (name) => [[`${name}_biasRate`, 'f32'], [`${name}_massScale`, 'f32'],
  [`${name}_impulseScale`, 'f32'], [`${name}_pad`, 'f32']];

Object.assign(STRUCTS, {
  // b4_cuda::pgsmanifold::Params (224 bytes, align 16), passed by value; its Softness members as four floats each
  PgsParams: { size: 224, align: 16, fields: [
    ['h', 'f32'], ['invH', 'f32'], ['dt', 'f32'], ['invDt', 'f32'],
    ...softness('contactSoftness'), ...softness('staticSoftness'),
    ['contactSpeed', 'f32'], ['maxLinearSpeed', 'f32'], ['maxAngularSpeed', 'f32'], ['linearDamping', 'f32'],
    ['angularDamping', 'f32'], ['restitutionThreshold', 'f32'], ['warmStartScale', 'f32'],
    ['warmStartTolerance2', 'f32'], ['speculativeDistance', 'f32'], ['enableGyroscopic', 'i32'],
    ['deferNormalImpulseAccumulation', 'i32'], ['pushPassFriction', 'i32'], ['twistFriction', 'f32'],
    ['robotContactErp', 'f32'], ['staticContactErp', 'f32'], ['restOffset', 'f32'], ['recycleDistance', 'f32'],
    ['recycleAngularDistance', 'f32'], ['recycleDistanceMulti', 'f32'], ['recycleAngularDistanceMulti', 'f32'],
    ['persistentContacts', 'i32'], ['splitPush', 'i32'], ['frictionAnchors', 'i32'],
    ['restitutionPropagation', 'i32'], ['anchorMaxSlip', 'f32'], ['anchorMaxTwist', 'f32'],
    ['pushVelocities', 'ptr64'],         // byte 152 (with splitPush)
    ['collidableFlags', 'ptr64'],        // byte 160
    ['bodyProps', 'ptr64'],              // byte 168: const b4_BodyProperties*, or null
    ['triTangentVels', 'ptr64'], ['bodyTriTangentOffsets', 'ptr64'], ['bodyTriTangentCounts', 'ptr64'],
    ['gravity', 'float4'],               // byte 208
  ] },
});

// Params' bodyProps (argument argIndex), for the kernels that read it. (`partial`: the replay does not ask for its other
// pointers, which these kernels do not read: see wgsl/pgs/pgs_params.wgsl.)
const bodyPropsPointer = (argIndex) => [[argIndex, 168, 'bodyProps', 'BodyProperties']];

// solvePass(): 8 colour launches of grid.x * grid.y * grid.z / 8 workgroups of 32 (a warp per cell)
const solvePassArgs = [['masses', 'ptr', 'BodyMass'], ['states', 'ptr', 'BodyState'],
  ['constraints', 'ptr', 'ContactConstraint'], ['gN', 'ptr', 'u32'], ['gOffsets', 'ptr', 'u32'],
  ['batchSizes', 'ptr', 'i32'], ['colour', 'i32'], ['grid', 'int4'], ['p', 'PgsParams']];

// (compare, for the replay test: 'float' for buffers of floats only, and { floats, ints } for records of floats with
// int words - a ContactConstraint's bodyA, bodyB, pointCount, batch - so that a zero compares as a float. Values that
// cancel to zero come out as 0 on one engine and ~1e-12 on the other, as the CPU build (GCC -O3 -march=x86-64-v3)
// and the GPU's compiler fuse different multiply-adds; and the CPU's fminf/fmaxf (glibc) return +0 where the GPU's
// min/max return -0 (a twist impulse clamped to [-0, +0]).)
const constraintWords = { floats: 384, ints: [92, 93, 94, 95] };
const solvePassCompare = { 1: 'float', 2: constraintWords };

export const PGS_KERNELS = {
  stampSlotsKernel: {
    file: 'pgs/stampSlotsKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['contacts', 'ptr', 'Contact4'], ['gCount', 'ptr', 'i32']],
  },
  prepareBodiesKernel: {
    file: 'pgs/prepareBodiesKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['bodies', 'ptr', 'Body'], ['inertias', 'ptr', 'Inertia'], ['states', 'ptr', 'BodyState'],
      ['masses', 'ptr', 'BodyMass'], ['localAabbs', 'ptr', 'vec4<f32>'], ['list', 'ptr', 'i32'], ['gCount', 'ptr', 'i32'],
      ['bodyProps', 'ptr', 'BodyProperties']],
    compare: { 2: 'float', 3: 'float', 4: 'float' },
  },
  prepareContactsKernel: {
    file: 'pgs/prepareContactsKernel.wgsl', block: [64, 1, 1], partial: true,
    args: [['n', 'i32'], ['contacts', 'ptr', 'Contact4'], ['bodies', 'ptr', 'Body'], ['states', 'ptr', 'BodyState'],
      ['masses', 'ptr', 'BodyMass'], ['constraints', 'ptr', 'ContactConstraint'], ['prevWarm', 'ptr', 'WarmContact'],
      ['prevKeys', 'ptr', 'vec2<u32>'], ['prevOrder', 'skip'], ['prevImpulses', 'ptr', 'WarmImpulse'],
      ['numPrev', 'i32'], ['nextWarm', 'ptr', 'WarmContact'], ['nextKeys', 'ptr', 'vec2<u32>'], ['sortedSlots', 'i32'],
      ['p', 'PgsParams'], ['gCount', 'ptr', 'i32'], ['gNumPrev', 'ptr', 'i32']],
    compare: { 5: constraintWords, 11: { floats: 240, ints: [0, 1, 2, 3] } },
  },
  // (the warm start's fused with the velocities' integration: each body gathers the impulses of its own manifolds)
  warmRefKeysKernel: {
    file: 'pgs/warmRefKeysKernel.wgsl', block: [64, 1, 1],
    args: [['capacity', 'i32'], ['constraints', 'ptr', 'ContactConstraint'], ['gCount', 'ptr', 'i32'],
      ['masses', 'ptr', 'BodyMass'], ['sentinel', 'u32'], ['keys', 'ptr', 'u32'], ['refs', 'ptr', 'i32']],
  },
  warmRangesKernel: {
    file: 'pgs/warmRangesKernel.wgsl', block: [64, 1, 1],
    args: [['total', 'i32'], ['keys', 'ptr', 'u32'], ['sentinel', 'u32'], ['ranges', 'ptr', 'i32']],
  },
  integrateVelocitiesWarmKernel: {
    file: 'pgs/integrateVelocitiesWarmKernel.wgsl', block: [64, 1, 1], partial: true,
    args: [['n', 'i32'], ['bodies', 'ptr', 'Body'], ['masses', 'ptr', 'BodyMass'], ['states', 'ptr', 'BodyState'],
      ['p', 'PgsParams'], ['constraints', 'ptr', 'ContactConstraint'], ['refs', 'ptr', 'i32'],
      ['ranges', 'ptr', 'vec2<i32>']],
    embedded: bodyPropsPointer(4),
    compare: { 3: 'float' },
  },
  integratePositionsKernel: {
    file: 'pgs/integratePositionsKernel.wgsl', block: [64, 1, 1], partial: true,
    args: [['n', 'i32'], ['masses', 'ptr', 'BodyMass'], ['states', 'ptr', 'BodyState'], ['p', 'PgsParams'],
      ['list', 'ptr', 'i32'], ['gCount', 'ptr', 'i32']],
    embedded: bodyPropsPointer(3),
    compare: { 2: 'float' },
  },
  'solvePassKernel<PASS_PUSH>': {
    file: 'pgs/solvePassKernel_PASS_PUSH.wgsl', block: [32, 1, 1], args: solvePassArgs, partial: true,
    compare: solvePassCompare,
  },
  'solvePassKernel<PASS_RELAX>': {
    file: 'pgs/solvePassKernel_PASS_RELAX.wgsl', block: [32, 1, 1], args: solvePassArgs, partial: true,
    compare: solvePassCompare,
  },
  storeImpulsesKernel: {
    file: 'pgs/storeImpulsesKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['constraints', 'ptr', 'ContactConstraint'], ['contacts', 'ptr', 'Contact4'],
      ['impulses', 'ptr', 'WarmImpulse'], ['sortData', 'skip'], ['sortedSlots', 'i32'],
      ['gCount', 'ptr', 'i32'], ['anchorBodies', 'skip'], ['anchorStates', 'skip'],
      ['anchorWarm', 'skip'], ['maxSlip', 'f32'], ['maxTwist', 'f32']],
    compare: { 3: 'float' },
  },
  finalizeBodiesKernel: {
    file: 'pgs/finalizeBodiesKernel.wgsl', block: [64, 1, 1],
    args: [['n', 'i32'], ['bodies', 'ptr', 'Body'], ['states', 'ptr', 'BodyState'], ['list', 'ptr', 'i32'],
      ['gCount', 'ptr', 'i32'], ['bodyProps', 'ptr', 'BodyProperties']],
    compare: { 1: { floats: 80, ints: [16] } },
  },
};

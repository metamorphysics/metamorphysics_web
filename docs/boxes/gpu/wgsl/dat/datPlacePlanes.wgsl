// dat_kernels_cuda.cu: datPlacePlanes - each round: the pair's plane at the step's end, per side (2c: A, 2c + 1: B).
// (Left out: compound children - the planes' child - and a pair count on the device.)
#include "dat/dat_math.wgsl"
struct Pose { p: vec3<f32>, q: vec4<f32> }
// Where a body ends the step as far as its partners know: the solver's pose, or its fallback's.
fn endPose(b: i32) -> Pose {
  if (fallback_[b] != 0) {
    return Pose(fbPos[b].xyz, fbQuat[b]);
  }
  return Pose(bodies[b].pos.xyz, bodies[b].quat);
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = i32(gid.x);
  if (c >= P.slots || (notNull(7u) && counters[P.gate_off] <= 0)) {   // (gated: a round the device skips)
    return;
  }
  planeBody[2 * c] = -1;
  planeBody[2 * c + 1] = -1;
  let a = pairBody[8 * c];
  if (a < 0) {
    return;
  }
  let b = pairBody[8 * c + 1];
  let startA = pairBody[8 * c + 2];
  let endA_ = pairBody[8 * c + 3];
  let startB = pairBody[8 * c + 4];
  let endB_ = pairBody[8 * c + 5];
  let fixedA = bodies[a].invMass <= 0.0 || fallback_[a] != 0;
  let fixedB = bodies[b].invMass <= 0.0 || fallback_[b] != 0;
  if (fixedA && fixedB) {
    return;
  }
  let n = pairN[c].xyz;
  let pa = endPose(a);
  let pb = endPose(b);
  var maxA = -1.0e30;
  for (var i = startA; i < endA_; i++) {
    maxA = mx(maxA, d3(n, pa.p + qrotate(pa.q, vertices[i].xyz)));
  }
  var minB = 1.0e30;
  for (var i = startB; i < endB_; i++) {
    minB = mn(minB, d3(n, pb.p + qrotate(pb.q, vertices[i].xyz)));
  }
  var s = share[c];
  if (fixedB) {
    s = 1.0;
  } else if (fixedA) {
    s = 0.0;
  }
  let room = mx(P.skin, overlap[c]) - (maxA - minB);   // < 0: the excess to take back
  if (room >= 0.0) {
    s = 0.5;
  }
  if (!fixedA) {
    let k = 2 * c;
    planeBody[k] = a;
    planeN[k] = vec4<f32>(n, planeN[k].w);
    planeLimit[k] = maxA + s * room;
    planeStart[k] = startA;
    planeEnd[k] = endA_;
  }
  if (!fixedB) {
    let k = 2 * c + 1;
    planeBody[k] = b;
    planeN[k] = vec4<f32>(-n, planeN[k].w);
    planeLimit[k] = -(minB - (1.0 - s) * room);
    planeStart[k] = startB;
    planeEnd[k] = endB_;
  }
}

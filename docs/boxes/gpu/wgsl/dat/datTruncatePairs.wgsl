// dat_kernels_cuda.cu: datTruncatePairs<true> (planeAxis) - per manifold, once per step: the plane between its two
// hulls at the step's start, and each side's truncation of its step along its trajectory against it (bodyT); for mode
// "project", the pair. (Left out: compound children, DaT flags per shape.)
#include "dat/dat_math.wgsl"
const AXIS_WORK: i32 = 8192;   // (faces x vertices of a pair past which its manifold's normal is kept)

struct Side { start: i32, end: i32, poly: i32 }

fn isHull(body: i32) -> bool { return collidables[bodies[body].collidableIdx].shapeType == SHAPE_CONVEX_HULL; }
fn hullOf(body: i32) -> Side {
  let poly = collidables[bodies[body].collidableIdx].shapeIndex;
  let first = polyhedra[poly].vertexOffset;
  return Side(first, first + polyhedra[poly].numVertices, poly);
}

// The farthest a side's vertices reach along m with its body at (c0, q0) (x) and at (c1, q1) (y).
fn reachAlong(s: Side, m: vec3<f32>, c0: vec3<f32>, q0: vec4<f32>, c1: vec3<f32>, q1: vec4<f32>) -> vec2<f32> {
  var a = -1.0e30;
  var b = -1.0e30;
  for (var i = s.start; i < s.end; i++) {
    let v = vertices[i].xyz;
    a = mx(a, d3(m, c0 + qrotate(q0, v)));
    b = mx(b, d3(m, c1 + qrotate(q1, v)));
  }
  return vec2<f32>(a, b);
}

// separatingAxis's running state (a lambda's captures in the CUDA source)
var<private> best: f32;
var<private> axis: vec3<f32>;
fn tryAxis(m: vec3<f32>, A: Side, B: Side, qa0: vec4<f32>, qa1: vec4<f32>, dxa: vec3<f32>, cb0: vec3<f32>,
           qb0: vec4<f32>, qb1: vec4<f32>, cb1: vec3<f32>, allow: f32) {
  let a = reachAlong(A, m, vec3<f32>(0.0), qa0, dxa, qa1);
  let b = reachAlong(B, -m, cb0, qb0, cb1, qb1);
  let start = a.x + b.x;
  if (start > allow) {
    return;   // (does not separate them at the start as n does)
  }
  let crossed = (a.y + b.y) - mx(P.skin, start);
  if (crossed < best - EXCESS_TOL) {
    best = crossed;
    axis = m;
  }
}

// The pair's plane normal (from A to B), of the manifold's and the hulls' face normals, that separates the hulls at
// the start as well as n does and that the solver's step crosses least; n where it is not crossed.
fn separatingAxis(n: vec3<f32>, A: Side, B: Side, qa0: vec4<f32>, qa1: vec4<f32>, dxa: vec3<f32>, cb0: vec3<f32>,
                  qb0: vec4<f32>, qb1: vec4<f32>, dxb: vec3<f32>) -> vec3<f32> {
  let cb1 = cb0 + dxb;
  let a = reachAlong(A, n, vec3<f32>(0.0), qa0, dxa, qa1);
  let b = reachAlong(B, -n, cb0, qb0, cb1, qb1);
  let allow = mx(P.skin, a.x + b.x);
  best = (a.y + b.y) - allow;
  if (!(best > EXCESS_TOL)) {
    return n;
  }
  let fa = polyhedra[A.poly].numFaces;
  let fb = polyhedra[B.poly].numFaces;
  if ((fa + fb) * ((A.end - A.start) + (B.end - B.start)) > AXIS_WORK) {
    return n;
  }
  axis = n;
  let turnedA = any(qa0 != qa1);
  let turnedB = any(qb0 != qb1);
  for (var f = 0; f < fa + fb; f++) {   // A's faces at start, end and midpoint orientation; B's (from A to B: -)
    let sideA = f < fa;
    let turned = select(turnedB, turnedA, sideA);
    let faceIndex = select(polyhedra[B.poly].faceOffset + f - fa, polyhedra[A.poly].faceOffset + f, sideA);
    let local = faces[faceIndex].plane.xyz;
    let sign = select(-1.0, 1.0, sideA);
    let m0 = sign * qrotate(select(qb0, qa0, sideA), local);
    tryAxis(m0, A, B, qa0, qa1, dxa, cb0, qb0, qb1, cb1, allow);
    if (turned) {
      let m1 = sign * qrotate(select(qb1, qa1, sideA), local);
      tryAxis(m1, A, B, qa0, qa1, dxa, cb0, qb0, qb1, cb1, allow);
      let sum = m0 + m1;
      if (d3(sum, sum) > 1.0e-6) {
        tryAxis(norm3(sum), A, B, qa0, qa1, dxa, cb0, qb0, qb1, cb1, allow);
      }
    }
  }
  return axis;
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = i32(gid.x);
  if (c >= P.slots) {
    return;
  }
  pairBody[8 * c] = -1;
  if (c >= gCount[0] || i32(contacts[c].worldNormalOnB.w) <= 0) {
    return;
  }
  let a = abs(contacts[c].bodyAPtrAndSignBit);
  let b = abs(contacts[c].bodyBPtrAndSignBit);
  var n = -norm3(contacts[c].worldNormalOnB.xyz);
  if (!isHull(a) || !isHull(b)) {
    return;
  }
  let A = hullOf(a);
  let B = hullOf(b);

  let ca0 = vec3<f32>(0.0);   // (everything relative to A's start: float32 precision)
  let cb0 = pos0[b].xyz - pos0[a].xyz;
  let qa0 = quat0[a];
  let qb0 = quat0[b];
  let qa1 = bodies[a].quat;
  let qb1 = bodies[b].quat;
  let dxa = bodies[a].pos.xyz - pos0[a].xyz;
  let dxb = bodies[b].pos.xyz - pos0[b].xyz;
  let turnA = rotationDelta(qa0, qa1);
  let turnB = rotationDelta(qb0, qb1);
  n = norm3(separatingAxis(n, A, B, qa0, qa1, dxa, cb0, qb0, qb1, dxb));

  // the hulls' supports along n at the start, and how far each moved towards the other (Eq. 9, 10)
  var maxA = -1.0e30;
  var approachA = 0.0;
  for (var i = A.start; i < A.end; i++) {
    let v = vertices[i].xyz;
    let r0 = qrotate(qa0, v);
    maxA = mx(maxA, d3(n, ca0 + r0));
    approachA = mx(approachA, d3(n, dxa + qrotate(qa1, v) - r0));
  }
  var minB = 1.0e30;
  var approachB = 0.0;
  for (var i = B.start; i < B.end; i++) {
    let v = vertices[i].xyz;
    let r0 = qrotate(qb0, v);
    minB = mn(minB, d3(n, cb0 + r0));
    approachB = mx(approachB, -d3(n, dxb + qrotate(qb1, v) - r0));
  }

  // the plane (Eq. 11): in a gap - or an overlap within the skin - each side's share in proportion to its approach
  let gap = minB - maxA + P.skin;
  var limitA = 0.5 * (maxA + minB);
  var limitB = limitA;
  if (gap > 1.0e-7) {
    var lam = 0.5;
    if (approachA + approachB > 0.0) {
      lam = clampf(approachA / (approachA + approachB), 0.05, 0.95);
    }
    let plane = maxA - 0.5 * P.skin + lam * gap;
    limitA = plane + 0.5 * P.skin;
    limitB = plane - 0.5 * P.skin;
  }

  let dynamicA = bodies[a].invMass > 0.0;
  let dynamicB = bodies[b].invMass > 0.0;
  var shareA = 0.5;   // A's share of an excess (all of it facing a static body)
  if (!dynamicB) {
    shareA = 1.0;
  } else if (!dynamicA) {
    shareA = 0.0;
  } else if (approachA + approachB > 0.0) {
    shareA = clampf(approachA / (approachA + approachB), 0.05, 0.95);
  }
  pairBody[8 * c] = a;
  pairBody[8 * c + 1] = b;
  pairBody[8 * c + 2] = A.start;
  pairBody[8 * c + 3] = A.end;
  pairBody[8 * c + 4] = B.start;
  pairBody[8 * c + 5] = B.end;
  pairBody[8 * c + 6] = -1;
  pairBody[8 * c + 7] = -1;
  pairN[c] = vec4<f32>(n, pairN[c].w);
  overlap[c] = maxA - minB;
  share[c] = shareA;

  if (dynamicA && (len3(dxa) > 0.0 || turnA.angle != 0.0)) {
    var t = 1.0;
    for (var i = A.start; i < A.end; i++) {
      t = mn(t, vertexTruncation(n, limitA, ca0, dxa, turnA, qrotate(qa0, vertices[i].xyz), P.samples, P.gamma));
    }
    if (t < 1.0) {
      atomicMin(&bodyT[a], bitcast<i32>(t));   // (non-negative floats order as their bits)
    }
  }
  if (dynamicB && (len3(dxb) > 0.0 || turnB.angle != 0.0)) {
    var t = 1.0;
    for (var i = B.start; i < B.end; i++) {
      t = mn(t, vertexTruncation(-n, -limitB, cb0, dxb, turnB, qrotate(qb0, vertices[i].xyz), P.samples, P.gamma));
    }
    if (t < 1.0) {
      atomicMin(&bodyT[b], bitcast<i32>(t));
    }
  }
}

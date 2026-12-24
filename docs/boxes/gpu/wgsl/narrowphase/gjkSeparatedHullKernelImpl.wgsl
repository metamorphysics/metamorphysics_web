// support_contacts_cuda.cu: gjkSeparatedHullKernelImpl - a pair the separating axis tests found apart but within the
// speculative distance (hasSeparatingAxis 2): GJK's closest points and axis, and the manifold of the two faces that
// support the hulls along it (b4_cuGjkSeparatedHullContact). Its result in hasSeparatingAxis: 0 further apart than that
// distance after all, 1 overlapping within the tolerance (face clipping's), 3 with up to 4 points on B (w: their
// separations) in worldVertsB2, their number in clippingFaces.w, and the axis, B to A, in separatingNormals.
// (CUDA's threads each own a workspace and go over the pairs in strides of their number; the workspace is function
// memory here, and the stride the launch's size. Left out: supportIndex, which that kernel ignores too.)
#include "narrowphase/np_common.wgsl"
#include "narrowphase/speculative.wgsl"
#include "narrowphase/gjk.wgsl"
#include "narrowphase/face_manifold.wgsl"

const COLLISION_TOLERANCE: f32 = 1.0e-4;   // Jolt's cDefaultCollisionTolerance

fn separatedPair(i: i32) {
  if (hasSeparatingAxis[i] != 2) {
    return;
  }
  let bodyA = pairs[i].x;
  let bodyB = pairs[i].y;
  speculativeFromDevice();
  speculativeForPair(bodyA, bodyB);
  let maxSeparation = specConvex;
  if (maxSeparation <= 0.0) {
    hasSeparatingAxis[i] = 0;
    return;
  }
  let hullA = convexShapes[collidables[bodies[bodyA].collidableIdx].shapeIndex];
  let hullB = convexShapes[collidables[bodies[bodyB].collidableIdx].shapeIndex];
  // (positions relative to A's: a difference of nearby floats)
  let offset = bodies[bodyA].pos.xyz;
  let transform1 = mat44Rotation(bodies[bodyA].quat);
  var transform2 = mat44Rotation(bodies[bodyB].quat);
  transform2.c3 = bodies[bodyB].pos.xyz - offset;
  let bToA = Mat44(mul3x3T(transform1, transform2.c0), mul3x3T(transform1, transform2.c1),
                   mul3x3T(transform1, transform2.c2), mul3x3T(transform1, transform2.c3));
  var v = mulPoint(bToA, hullB.localCenter.xyz) - hullA.localCenter.xyz;
  if (lengthSq(v) <= 1.0e-12) {
    v = vec3<f32>(1.0, 0.0, 0.0);
  }
  let maxDistSq = maxSeparation * maxSeparation;
  let gjk = gjkClosestPoints(hullA, hullB, bToA, COLLISION_TOLERANCE, maxDistSq, v);
  if (gjk.distSq > maxDistSq) {
    hasSeparatingAxis[i] = 0;
    return;
  }
  if (gjk.distSq <= 0.0) {
    hasSeparatingAxis[i] = 1;
    return;
  }
  v = gjk.v;
  // v must be a separating axis: GJK can stop early with one that is not when two thin hulls barely overlap
  let pCert = hullSupport(hullA.vertexOffset, hullA.numVertices, v);
  let qCert = mulPoint(bToA, hullSupport(hullB.vertexOffset, hullB.numVertices, mul3x3T(bToA, -v)));
  if (dotj(qCert - pCert, v) <= COLLISION_TOLERANCE * sqrt(gjk.distSq)) {
    hasSeparatingAxis[i] = 1;
    return;
  }

  let p1 = mulPoint(transform1, gjk.pointA);
  let p2 = mulPoint(transform1, gjk.pointB);
  let axisWorld = mul3x3(transform1, v);   // A towards B
  let normalAtoB = axisWorld / sqrt(lengthSq(axisWorld));
  var face1: Polygon;
  var face2: Polygon;
  supportingFace(hullA, -v, transform1, &face1);
  supportingFace(hullB, mul3x3T(bToA, v), transform2, &face2);
  var points1: Polygon;
  var points2: Polygon;
  manifoldBetweenTwoFaces(p1, p2, axisWorld, max(maxSeparation, 0.02) + 1.0e-3, &face1, &face2, &points1, &points2);
  if (points1.n > 4) {
    pruneContactPoints(normalAtoB, &points1, &points2);
  }
  let count = min(min(points1.n, 4), P.vertexFaceCapacity);
  for (var k = 0; k < count; k++) {
    let wA = offset + points1.p[k];
    let wB = offset + points2.p[k];
    worldVertsB2[i * P.vertexFaceCapacity + k] = vec4<f32>(wB, dotj(wB - wA, normalAtoB));
  }
  clippingFaces[i].w = count;
  separatingNormals[i] = vec4<f32>(-normalAtoB, 0.0);
  hasSeparatingAxis[i] = 3;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var numPairs = P.numPairs;
  if (notNull(17u)) {
    numPairs = min(numPairs, gNumPairs[0]);
  }
  let stride = i32(P.gridX) * 64;
  for (var i = i32(gid.x); i < numPairs; i += stride) {
    separatedPair(i);
  }
}

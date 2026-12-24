// narrowphase/gjk/convex_contact_jolt.h, convex_support.h: Jolt's contact manifold of two supporting faces. Its
// polygons are arrays of this many points here (Jolt's 32 and 64): faces of at most 8 vertices, which two boxes' faces
// clipped by each other have; a hull with larger faces needs a larger MAX_FACE_VERTICES.
const MAX_FACE_VERTICES: i32 = 8;
struct Polygon { n: i32, p: array<vec3<f32>, MAX_FACE_VERTICES> }

fn pushPoint(poly: ptr<function, Polygon>, v: vec3<f32>) {
  if ((*poly).n < MAX_FACE_VERTICES) {
    (*poly).p[(*poly).n] = v;
    (*poly).n++;
  }
}

// GetSupportingFace of a hull (SHAPE_POINT_CLOUD): of the faces with the vertex furthest against dir, the one that
// faces dir the least, transformed. (On an exact tie Jolt's own face order at that vertex decides; a box's vertex has
// three faces, whose order there is the faces' own, so the first here is Jolt's.)
fn supportingFace(hull: ConvexPolyhedron, dir: vec3<f32>, m: Mat44, out: ptr<function, Polygon>) {
  (*out).n = 0;
  var supportPoint = 0;
  var supportDist = dotj(vertices[hull.vertexOffset].xyz, dir);
  for (var v = 1; v < hull.numVertices; v++) {
    let dist = dotj(vertices[hull.vertexOffset + v].xyz, dir);
    if (dist < supportDist) {
      supportDist = dist;
      supportPoint = v;
    }
  }
  var bestDot = FLT_MAX;
  var bestFace = 0;
  for (var f = 0; f < hull.numFaces; f++) {
    let face = faces[hull.faceOffset + f];
    var has = false;
    for (var k = 0; k < face.numIndices; k++) {
      if (indices[face.indexOffset + k] == supportPoint) {
        has = true;
        break;
      }
    }
    if (has) {
      let n = face.plane.xyz;
      let d = dotj(n, dir) / sqrt(lengthSq(n));
      if (d < bestDot) {
        bestDot = d;
        bestFace = f;
      }
    }
  }
  let face = faces[hull.faceOffset + bestFace];
  for (var k = 0; k < face.numIndices; k++) {
    pushPoint(out, mulPoint(m, vertices[hull.vertexOffset + indices[face.indexOffset + k]].xyz));
  }
}

// ClipPolyVsPlane: the part of src on the positive side of the plane
fn clipPolyVsPlane(src: ptr<function, Polygon>, planeOrigin: vec3<f32>, planeNormal: vec3<f32>,
                   out: ptr<function, Polygon>) {
  (*out).n = 0;
  let n = (*src).n;
  var e1 = (*src).p[n - 1];
  var prevNum = dotj(planeOrigin - e1, planeNormal);
  var prevInside = prevNum < 0.0;
  for (var j = 0; j < n; j++) {
    let e2 = (*src).p[j];
    let num = dotj(planeOrigin - e2, planeNormal);
    var curInside = num < 0.0;
    if (curInside != prevInside) {
      let e12 = e2 - e1;
      let denom = dotj(e12, planeNormal);
      if (denom != 0.0) {
        pushPoint(out, e1 + (prevNum / denom) * e12);
      } else {
        curInside = prevInside;
      }
    }
    if (curInside) {
      pushPoint(out, e2);
    }
    prevNum = num;
    prevInside = curInside;
    e1 = e2;
  }
}

// ManifoldBetweenTwoFaces, for faces of at least three vertices (a hull's; Jolt's case of an edge is left out): face 2
// clipped by face 1 along the axis (1 towards 2), its points kept that are less than maxDistance in front of face 1's
// plane, with their projections onto it; the closest points when nothing is left
fn manifoldBetweenTwoFaces(contactPoint1: vec3<f32>, contactPoint2: vec3<f32>, axis: vec3<f32>, maxDistance: f32,
                           face1: ptr<function, Polygon>, face2: ptr<function, Polygon>,
                           points1: ptr<function, Polygon>, points2: ptr<function, Polygon>) {
  (*points1).n = 0;
  (*points2).n = 0;
  if ((*face1).n >= 3 && (*face2).n >= 3) {
    let planeOrigin = (*face1).p[0];
    let firstEdge = (*face1).p[1] - planeOrigin;
    // ClipPolyVsPoly
    var clipped = *face2;
    var tmp: Polygon;
    let n1 = (*face1).n;
    for (var i = 0; i < n1; i++) {
      let clipE1 = (*face1).p[i];
      let clipE2 = (*face1).p[(i + 1) % n1];
      clipPolyVsPlane(&clipped, clipE1, cross(axis, clipE2 - clipE1), &tmp);
      clipped = tmp;
      if (clipped.n < 3) {
        clipped.n = 0;
        break;
      }
    }
    let planeNormal = cross(firstEdge, (*face1).p[2] - planeOrigin);
    let axisLenSq = lengthSq(axis);
    let axisDotNormal = dotj(axis, planeNormal);
    if (axisDotNormal * axisDotNormal > 1.0e-6 * axisLenSq * lengthSq(planeNormal)) {
      let axisLen = sqrt(axisLenSq);
      for (var i = 0; i < clipped.n; i++) {
        let p2 = clipped.p[i];
        let distance = dotj(p2 - planeOrigin, planeNormal) / axisDotNormal;
        if (distance * axisLen < maxDistance) {
          pushPoint(points1, p2 - distance * axis);
          pushPoint(points2, p2);
        }
      }
    }
  }
  if ((*points1).n == 0) {
    pushPoint(points1, contactPoint1);
    pushPoint(points2, contactPoint2);
  }
}

// PruneContactPoints: at most 4 points, by (distance to the origin) x (depth), then the largest area
fn pruneContactPoints(axis: vec3<f32>, points1: ptr<function, Polygon>, points2: ptr<function, Polygon>) {
  let minDistanceSq = 1.0e-6;
  let n = (*points1).n;
  var projected: array<vec3<f32>, MAX_FACE_VERTICES>;
  var depthSq: array<f32, MAX_FACE_VERTICES>;
  for (var i = 0; i < n; i++) {
    let v1 = (*points1).p[i];
    projected[i] = v1 - dotj(v1, axis) * axis;
    depthSq[i] = max(minDistanceSq, lengthSq((*points2).p[i] - v1));
  }
  var point1 = 0;
  var val = max(minDistanceSq, lengthSq(projected[0])) * depthSq[0];
  for (var i = 0; i < n; i++) {
    let v = max(minDistanceSq, lengthSq(projected[i])) * depthSq[i];
    if (v > val) {
      val = v;
      point1 = i;
    }
  }
  let point1v = projected[point1];
  var point2 = -1;
  val = -FLT_MAX;
  for (var i = 0; i < n; i++) {
    if (i != point1) {
      let v = max(minDistanceSq, lengthSq(projected[i] - point1v)) * depthSq[i];
      if (v > val) {
        val = v;
        point2 = i;
      }
    }
  }
  let point2v = projected[point2];
  var point3 = -1;
  var point4 = -1;
  var minVal = 0.0;
  var maxVal = 0.0;
  let perp = cross(point2v - point1v, axis);
  for (var i = 0; i < n; i++) {
    if (i != point1 && i != point2) {
      let v = dotj(perp, projected[i] - point1v);
      if (v < minVal) {
        minVal = v;
        point3 = i;
      } else if (v > maxVal) {
        maxVal = v;
        point4 = i;
      }
    }
  }
  let all1 = *points1;
  let all2 = *points2;
  (*points1).n = 0;
  (*points2).n = 0;
  let keep = vec4<i32>(point1, point3, point2, point4);
  for (var k = 0; k < 4; k++) {
    let i = keep[k];
    if (i >= 0) {
      pushPoint(points1, all1.p[i]);
      pushPoint(points2, all2.p[i]);
    }
  }
}

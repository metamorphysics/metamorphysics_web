// b4_SatClipHullContactsCUDA.cu: findClippingFacesKernelImpl - for an overlapping pair (hasSeparatingAxis 1) the
// contact feature Box3D's way (b4_cuChooseClipFeature): the reference face, A's or B's, whichever separates the hulls
// more, its polygon (worldVertsA1) and normal (worldNormalsA1, w the face's separation), the incident face's polygon
// (worldVertsB1), and, when the separating axis is an edge pair's, that pair's closest point as a candidate to take the
// face contact's place (in worldVertsA1's last slot, the axis before it). separatingNormals becomes the reference
// face's normal, B to A; clippingFacesOut (face of the reference, flagged when it is B's; the other face, flagged when
// there is an edge point; the two polygons' sizes).
#include "narrowphase/np_common.wgsl"
#include "narrowphase/fma_math.wgsl"
#include "narrowphase/clip_flags.wgsl"

fn faceNormal(face: i32) -> vec4<f32> { return vec4<f32>(faces[face].plane.xyz, 0.0); }

// b4_cuFaceQuery: the best face of `rf` against the other hull's vertices: its index and its separation (the other
// hull's support below its plane, > 0 apart)
struct FaceQuery { separation: f32, face: i32 }
fn faceQuery(rf: ConvexPolyhedron, posR: vec4<f32>, ornR: vec4<f32>, other: ConvexPolyhedron, posO: vec4<f32>,
             ornO: vec4<f32>) -> FaceQuery {
  let invO = quatInvert(ornO);
  let dp = posO - posR;
  var best = FaceQuery(-FLT_MAX, -1);
  for (var f = 0; f < rf.numFaces; f++) {
    let face = rf.faceOffset + f;
    if (faces[face].numIndices < 3) {
      continue;
    }
    let nW = quatRotatec(ornR, faceNormal(face));
    let nO = quatRotatec(invO, nW);
    let w = faces[face].plane.w + dot3c(nW, dp);
    var support = FLT_MAX;
    for (var v = 0; v < other.numVertices; v++) {
      support = min(support, dot3c(nO, vertices[other.vertexOffset + v]));
    }
    let separation = support + w;
    if (separation > best.separation) {
      best = FaceQuery(separation, f);
    }
  }
  return best;
}

// b4_cuIncidentFace: the face most anti-parallel to a world direction
fn incidentFace(hull: ConvexPolyhedron, orn: vec4<f32>, refNormal: vec4<f32>) -> i32 {
  var best = -1;
  var dmin = FLT_MAX;
  for (var f = 0; f < hull.numFaces; f++) {
    let face = hull.faceOffset + f;
    if (faces[face].numIndices < 3) {
      continue;
    }
    let d = dot3c(quatRotatec(orn, faceNormal(face)), refNormal);
    if (d < dmin) {
      dmin = d;
      best = f;
    }
  }
  return best;
}

// b4_cuSupportEdge: the edge whose ends both reach the hull's support along dLocal within eps, the most perpendicular
// to it; not found when a vertex supports the hull
struct SupportEdge { e0: vec4<f32>, e1: vec4<f32>, found: bool }
fn supportEdge(hull: ConvexPolyhedron, dLocal: vec4<f32>) -> SupportEdge {
  var support = -FLT_MAX;
  var low = FLT_MAX;
  for (var v = 0; v < hull.numVertices; v++) {
    let d = dot3c(dLocal, vertices[hull.vertexOffset + v]);
    support = max(support, d);
    low = min(low, d);
  }
  let eps = 1e-4 * (support - low) + 1e-7;
  var bestPerp = FLT_MAX;
  var found: SupportEdge;
  for (var f = 0; f < hull.numFaces; f++) {
    let face = faces[hull.faceOffset + f];
    for (var k = 0; k < face.numIndices; k++) {
      let a = vertices[hull.vertexOffset + indices[face.indexOffset + k]];
      let b = vertices[hull.vertexOffset + indices[face.indexOffset + (k + 1) % face.numIndices]];
      if (support - dot3c(dLocal, a) > eps || support - dot3c(dLocal, b) > eps) {
        continue;
      }
      let e = b - a;
      let len2 = dot3c(e, e);
      if (!(len2 > 1e-20)) {
        continue;
      }
      let perp = divcr(abs(dot3c(e, dLocal)), sqrtcr(len2));
      if (perp < bestPerp) {
        bestPerp = perp;
        found = SupportEdge(a, b, true);
      }
    }
  }
  return found;
}

// b4_cuClipFeature
struct ClipFeature {
  refIsB: bool,
  faceA: i32,
  faceB: i32,
  normal: vec4<f32>,
  edgePoint: vec4<f32>,
  hasEdgePoint: bool,
  faceSeparation: f32,
  slop: f32,
}

// b4_cuChooseClipFeature: sep points from B to A
fn chooseClipFeature(sep: vec4<f32>, hullA: ConvexPolyhedron, posA: vec4<f32>, ornA: vec4<f32>, hullB: ConvexPolyhedron,
                     posB: vec4<f32>, ornB: vec4<f32>) -> ClipFeature {
  var out: ClipFeature;
  let qa = faceQuery(hullA, posA, ornA, hullB, posB, ornB);
  let qb = faceQuery(hullB, posB, ornB, hullA, posA, ornA);
  let sepInA = quatRotatec(quatInvert(ornA), sep);
  let sepInB = quatRotatec(quatInvert(ornB), sep);
  var minA = FLT_MAX;
  var maxA = -FLT_MAX;
  var minB = FLT_MAX;
  var maxB = -FLT_MAX;
  for (var v = 0; v < hullA.numVertices; v++) {
    let d = dot3c(sepInA, vertices[hullA.vertexOffset + v]);
    minA = min(minA, d);
    maxA = max(maxA, d);
  }
  for (var v = 0; v < hullB.numVertices; v++) {
    let d = dot3c(sepInB, vertices[hullB.vertexOffset + v]);
    minB = min(minB, d);
    maxB = max(maxB, d);
  }
  let axisSeparation = minA - maxB + dot3c(sep, posA - posB);
  let faceSeparation = max(qa.separation, qb.separation);
  out.faceSeparation = faceSeparation;
  out.slop = min(0.005, 0.1 * min(maxA - minA, maxB - minB));
  if (qb.face >= 0 && (qa.face < 0 || qb.separation > qa.separation)) {
    out.refIsB = true;
    out.faceB = qb.face;
    out.normal = quatRotatec(ornB, faceNormal(hullB.faceOffset + qb.face));
    out.faceA = incidentFace(hullA, ornA, out.normal);
  } else {
    out.faceA = qa.face;
    out.normal = -quatRotatec(ornA, faceNormal(hullA.faceOffset + max(qa.face, 0)));
    out.faceB = incidentFace(hullB, ornB, -out.normal);
  }
  out.normal.w = 0.0;
  if (axisSeparation > faceSeparation + 1e-6) {
    let ea_ = supportEdge(hullA, -sepInA);
    let eb_ = supportEdge(hullB, sepInB);
    if (ea_.found && eb_.found) {
      let a0 = transformPointc(ea_.e0, posA, ornA);
      let a1 = transformPointc(ea_.e1, posA, ornA);
      let b0 = transformPointc(eb_.e0, posB, ornB);
      let b1 = transformPointc(eb_.e1, posB, ornB);
      let ea = a1 - a0;
      let eb = b1 - b0;
      let r = a0 - b0;
      let aa = dot3c(ea, ea);
      let bb = dot3c(eb, eb);
      let ab = dot3c(ea, eb);
      let c = dot3c(ea, r);
      let f = dot3c(eb, r);
      let denom = fma(aa, bb, -(ab * ab));
      if (denom > 1e-12 * aa * bb) {
        // the lines' closest points, within both edges
        let s = divcr(fma(ab, f, -(c * bb)), denom);
        let t = divcr(fma(aa, f, -(ab * c)), denom);
        if (s >= 0.0 && s <= 1.0 && t >= 0.0 && t <= 1.0) {
          let onA = a0 + ea * s;
          let onB = b0 + eb * t;
          out.edgePoint = vec4<f32>(onB.xyz, dot3c(onA - onB, sep));
          out.hasEdgePoint = true;
        }
      }
    }
    if (!out.hasEdgePoint &&
        ((axisSeparation > 0.0 && faceSeparation <= 0.0) || (axisSeparation > faceSeparation + out.slop))) {
      // the axis beats every face by more than the slop: B's support vertex along it
      var bestV = 0;
      var bestD = -FLT_MAX;
      for (var v = 0; v < hullB.numVertices; v++) {
        let d = dot3c(sepInB, vertices[hullB.vertexOffset + v]);
        if (d > bestD) {
          bestD = d;
          bestV = v;
        }
      }
      let onB = transformPointc(vertices[hullB.vertexOffset + bestV], posB, ornB);
      out.edgePoint = vec4<f32>(onB.xyz, axisSeparation);
      out.hasEdgePoint = true;
    }
  }
  return out;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var numPairs = P.numPairs;
  if (notNull(16u)) {
    numPairs = gNumPairs[0];
  }
  let i = i32(gid.x);
  if (i >= numPairs) {
    return;
  }
  if (hasSeparatingAxis[i] != 1) {
    return;
  }
  let bodyIndexA = pairs[i].x;
  let bodyIndexB = pairs[i].y;
  let hullA = convexShapes[collidables[rigidBodies[bodyIndexA].collidableIdx].shapeIndex];
  let hullB = convexShapes[collidables[rigidBodies[bodyIndexB].collidableIdx].shapeIndex];
  let posA = vec4<f32>(rigidBodies[bodyIndexA].pos.xyz, 0.0);
  let posB = vec4<f32>(rigidBodies[bodyIndexB].pos.xyz, 0.0);
  let ornA = rigidBodies[bodyIndexA].quat;
  let ornB = rigidBodies[bodyIndexB].quat;
  let sep = separatingNormals[i];
  let capacity = P.capacityWorldVerts;
  let base = i * capacity;

  let f = chooseClipFeature(vec4<f32>(sep.xyz, 0.0), hullA, posA, ornA, hullB, posB, ornB);
  separatingNormals[i] = f.normal;

  // b4_cuClipFeatureFaces: the polygons (the reference polygon leaves worldVertsA1's last two slots free)
  let refFace = select(f.faceA, f.faceB, f.refIsB);
  let incFace = select(f.faceB, f.faceA, f.refIsB);
  var refNormal = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  var nr = 0;
  var ni = 0;
  if (refFace >= 0 && incFace >= 0) {
    var rh = hullA;
    var ih = hullB;
    var posR = posA;
    var posI = posB;
    var ornR = ornA;
    var ornI = ornB;
    if (f.refIsB) {
      rh = hullB;
      ih = hullA;
      posR = posB;
      posI = posA;
      ornR = ornB;
      ornI = ornA;
    }
    let fr = faces[rh.faceOffset + refFace];
    let fi = faces[ih.faceOffset + incFace];
    refNormal = quatRotatec(ornR, vec4<f32>(fr.plane.xyz, 0.0));
    nr = min(fr.numIndices, capacity - 2);
    ni = min(fi.numIndices, capacity - 2);
    for (var k = 0; k < nr; k++) {
      worldVertsA1[base + k] = transformPointc(vertices[rh.vertexOffset + indices[fr.indexOffset + k]], posR, ornR);
    }
    for (var k = 0; k < ni; k++) {
      worldVertsB1[base + k] = transformPointc(vertices[ih.vertexOffset + indices[fi.indexOffset + k]], posI, ornI);
    }
  }
  worldNormalsA1[i] = vec4<f32>(refNormal.xyz, f.faceSeparation);
  var x = -1;
  if (nr > 0) {
    x = select(f.faceA, f.faceB | CLIP_HULL_REFERENCE, f.refIsB);
  }
  var y = incFace;
  if (y >= 0 && f.hasEdgePoint && capacity >= 4) {
    worldVertsA1[base + capacity - 1] = f.edgePoint;
    worldVertsA1[base + capacity - 2] = vec4<f32>(sep.xyz, f.slop);
    y |= CLIP_EDGE_CANDIDATE;
  }
  clippingFacesOut[i] = vec4<i32>(x, y, nr, ni);
}

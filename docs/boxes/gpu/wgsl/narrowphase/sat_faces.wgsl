#include "narrowphase/sat_axis.wgsl"

// hullA's face normals
fn findSeparatingAxis(hullA: ConvexPolyhedron, hullB: ConvexPolyhedron, posA1: vec4<f32>, ornA: vec4<f32>,
                      posB1: vec4<f32>, ornB: vec4<f32>, deltaC2: vec4<f32>, sep: ptr<function, vec4<f32>>,
                      dmin: ptr<function, f32>, margin: f32) -> bool {
  var posA = posA1;
  posA.w = 0.0;
  var posB = posB1;
  posB.w = 0.0;
  let numFacesA = hullA.numFaces;
  for (var i = 0; i < numFacesA; i++) {
    let normal = faces[hullA.faceOffset + i].plane;
    var faceANormalWS = quatRotatec(ornA, normal);
    if (dot3c(deltaC2, faceANormalWS) < 0.0) {
      faceANormalWS = faceANormalWS * -1.0;
    }
    var d: f32;
    if (!testSepAxis(hullA, hullB, posA, ornA, posB, ornB, faceANormalWS, &d, margin)) {
      return false;
    }
    if (d < *dmin) {
      *dmin = d;
      *sep = faceANormalWS;
    }
  }
  if (dot3c(-deltaC2, *sep) > 0.0) {
    *sep = -(*sep);
  }
  return true;
}

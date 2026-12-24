#include "narrowphase/sat_axis.wgsl"

// the cross products of the hulls' unique edges
fn findSeparatingAxisEdgeEdge(hullA: ConvexPolyhedron, hullB: ConvexPolyhedron, posA1: vec4<f32>, ornA: vec4<f32>,
                              posB1: vec4<f32>, ornB: vec4<f32>, deltaC2: vec4<f32>, sep: ptr<function, vec4<f32>>,
                              dmin: ptr<function, f32>, margin: f32) -> bool {
  var posA = posA1;
  posA.w = 0.0;
  var posB = posB1;
  posB.w = 0.0;
  for (var e0 = 0; e0 < hullA.numUniqueEdges; e0++) {
    let edge0 = uniqueEdges[hullA.uniqueEdgesOffset + e0];
    let edge0World = quatRotatec(ornA, edge0);
    for (var e1 = 0; e1 < hullB.numUniqueEdges; e1++) {
      let edge1 = uniqueEdges[hullB.uniqueEdgesOffset + e1];
      let edge1World = quatRotatec(ornB, edge1);
      var crossje = cross3c(edge0World, edge1World);
      if (!isAlmostZero(crossje)) {
        crossje = normalize3c(crossje);
        if (dot3c(deltaC2, crossje) < 0.0) {
          crossje = crossje * -1.0;
        }
        let p0 = project(hullA, posA, ornA, crossje);
        let p1 = project(hullB, posB, ornB, crossje);
        if (projectionsApart(p0.mn, p0.mx, p1.mn, p1.mx, margin)) {
          return false;
        }
        let d0 = p0.mx - p1.mn;
        let d1 = p1.mx - p0.mn;
        let dist = select(d1, d0, d0 < d1);
        if (dist < *dmin) {
          *dmin = dist;
          *sep = crossje;
        }
      }
    }
  }
  if (dot3c(-deltaC2, *sep) > 0.0) {
    *sep = -(*sep);
  }
  return true;
}

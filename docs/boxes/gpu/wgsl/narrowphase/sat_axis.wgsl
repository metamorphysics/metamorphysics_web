// sat_cuda.cu's separating axis tests of two convex hulls (TestSepAxis, findSeparatingAxis,
// findSeparatingAxisEdgeEdge), for findSeparatingAxisVertexFaceKernelImpl and findSeparatingAxisEdgeEdgeKernelImpl.
// They read the hulls' faces, vertices and unique edges from the bindings faces, vertices, uniqueEdges; CUDA's
// pointer arguments sep and dmin are function pointers here.

fn testSepAxis(hullA: ConvexPolyhedron, hullB: ConvexPolyhedron, posA: vec4<f32>, ornA: vec4<f32>, posB: vec4<f32>,
               ornB: vec4<f32>, sepAxis: vec4<f32>, depth: ptr<function, f32>, margin: f32) -> bool {
  let p0 = project(hullA, posA, ornA, sepAxis);
  let p1 = project(hullB, posB, ornB, sepAxis);
  if (projectionsApart(p0.mn, p0.mx, p1.mn, p1.mx, margin)) {
    return false;
  }
  let d0 = p0.mx - p1.mn;
  let d1 = p1.mx - p0.mn;
  *depth = select(d1, d0, d0 < d1);
  return true;
}

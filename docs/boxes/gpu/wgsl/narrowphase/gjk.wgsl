// narrowphase/gjk/gjk_jolt.h: Jolt's GJKClosestPoint::GetClosestPoints and what it uses, on vec3<f32>. (DifferenceOf-
// Products and CrossPrecise are the versions with fused multiply-adds, as the CUDA source's; other sums of products are
// left to the compiler, as nvcc contracts them.)

struct Mat44 { c0: vec3<f32>, c1: vec3<f32>, c2: vec3<f32>, c3: vec3<f32> }

fn mat44Rotation(q: vec4<f32>) -> Mat44 {
  let tx = q.x + q.x;
  let ty = q.y + q.y;
  let tz = q.z + q.z;
  let xx = tx * q.x;
  let yy = ty * q.y;
  let zz = tz * q.z;
  let xy = tx * q.y;
  let xz = tx * q.z;
  let xw = tx * q.w;
  let yz = ty * q.z;
  let yw = ty * q.w;
  let zw = tz * q.w;
  return Mat44(vec3<f32>((1.0 - yy) - zz, xy + zw, xz - yw), vec3<f32>(xy - zw, (1.0 - zz) - xx, yz + xw),
               vec3<f32>(xz + yw, yz - xw, (1.0 - xx) - yy), vec3<f32>(0.0));
}
fn mul3x3(m: Mat44, v: vec3<f32>) -> vec3<f32> { return m.c0 * v.x + m.c1 * v.y + m.c2 * v.z; }
fn mul3x3T(m: Mat44, v: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(m.c0.x, m.c1.x, m.c2.x) * v.x + vec3<f32>(m.c0.y, m.c1.y, m.c2.y) * v.y +
         vec3<f32>(m.c0.z, m.c1.z, m.c2.z) * v.z;
}
fn mulPoint(m: Mat44, v: vec3<f32>) -> vec3<f32> { return mul3x3(m, v) + m.c3; }

fn lengthSq(v: vec3<f32>) -> f32 { return v.x * v.x + v.y * v.y + v.z * v.z; }
fn dotj(a: vec3<f32>, b: vec3<f32>) -> f32 { return a.x * b.x + a.y * b.y + a.z * b.z; }
fn differenceOfProducts(a: f32, b: f32, c: f32, d: f32) -> f32 {
  let cd = c * d;
  let err = fma(-c, d, cd);
  let dop = fma(a, b, -cd);
  return dop + err;
}
fn crossPrecise(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  let cd = a.yzx * b;
  let err = fma(-(a.yzx), b, cd);
  let dop = fma(a, b.yzx, -cd);
  return (dop + err).yzx;
}

// GetBaryCentricCoordinates of a line
fn baryLine(a: vec3<f32>, b: vec3<f32>) -> vec2<f32> {
  let ab = b - a;
  let denominator = lengthSq(ab);
  if (denominator < FLT_EPSILON * FLT_EPSILON) {
    return select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), lengthSq(a) < lengthSq(b));
  }
  let v = -dotj(a, ab) / denominator;
  return vec2<f32>(1.0 - v, v);
}
// GetBaryCentricCoordinates of a triangle
fn baryTriangle(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> vec3<f32> {
  let v0 = b - a;
  let v1 = c - a;
  let v2 = c - b;
  let d00 = lengthSq(v0);
  let d11 = lengthSq(v1);
  let d22 = lengthSq(v2);
  if (d00 <= d22) {
    let d01 = dotj(v0, v1);
    let denominator = differenceOfProducts(d00, d11, d01, d01);
    if (denominator <= 1.0e-6 * d00 * d11) {
      if (d00 > d11) {
        let uv = baryLine(a, b);
        return vec3<f32>(uv.x, uv.y, 0.0);
      }
      let uw = baryLine(a, c);
      return vec3<f32>(uw.x, 0.0, uw.y);
    }
    let a0 = dotj(a, v0);
    let a1 = dotj(a, v1);
    let v = differenceOfProducts(d01, a1, d11, a0) / denominator;
    let w = differenceOfProducts(d01, a0, d00, a1) / denominator;
    return vec3<f32>(1.0 - v - w, v, w);
  }
  let d12 = dotj(v1, v2);
  let denominator = differenceOfProducts(d11, d22, d12, d12);
  if (denominator <= 1.0e-6 * d11 * d22) {
    if (d11 > d22) {
      let uw = baryLine(a, c);
      return vec3<f32>(uw.x, 0.0, uw.y);
    }
    let vw = baryLine(b, c);
    return vec3<f32>(0.0, vw.x, vw.y);
  }
  let c1 = dotj(c, v1);
  let c2 = dotj(c, v2);
  let u = differenceOfProducts(d22, c1, d12, c2) / denominator;
  let v = differenceOfProducts(d11, c2, d12, c1) / denominator;
  return vec3<f32>(u, v, 1.0 - u - v);
}

// The closest point to the origin, and the vertices of the feature it is on (bit 0: a, 1: b, 2: c, 3: d)
struct Closest { p: vec3<f32>, bits: u32 }

fn closestOnLine(a: vec3<f32>, b: vec3<f32>) -> Closest {
  let uv = baryLine(a, b);
  if (uv.y <= 0.0) {
    return Closest(a, 1u);
  }
  if (uv.x <= 0.0) {
    return Closest(b, 2u);
  }
  return Closest(uv.x * a + uv.y * b, 3u);
}

// GetClosestPointOnTriangle<MustIncludeC = true> (all GetClosestPoints uses: the last point added is in the feature)
fn closestOnTriangle(inA: vec3<f32>, inB: vec3<f32>, inC: vec3<f32>) -> Closest {
  let ba = inA - inB;
  let bc = inC - inB;
  let swapAC = dotj(bc, bc) < dotj(ba, ba);
  let a = select(inA, inC, swapAC);
  let c = select(inC, inA, swapAC);
  let ab = inB - a;
  let ac = c - a;
  let n = crossPrecise(ab, ac);
  let nLenSq = lengthSq(n);
  if (nLenSq < 1.0e-10) {
    // Degenerate, fallback to vertices and edges
    var best = Closest(inC, 4u);
    var bestDistSq = lengthSq(inC);
    let acLenSq = lengthSq(ac);
    if (acLenSq > FLT_EPSILON * FLT_EPSILON) {
      let v = clamp(-dotj(a, ac) / acLenSq, 0.0, 1.0);
      let q = a + v * ac;
      let distSq = lengthSq(q);
      if (distSq < bestDistSq) {
        best = Closest(q, 5u);
        bestDistSq = distSq;
      }
    }
    let bcLenSq = lengthSq(bc);
    if (bcLenSq > FLT_EPSILON * FLT_EPSILON) {
      let v = clamp(-dotj(inB, bc) / bcLenSq, 0.0, 1.0);
      let q = inB + v * bc;
      let distSq = lengthSq(q);
      if (distSq < bestDistSq) {
        best = Closest(q, 6u);
        bestDistSq = distSq;
      }
    }
    return best;
  }
  // Check if P in vertex region outside A
  let ap = -a;
  let d1 = dotj(ab, ap);
  let d2 = dotj(ac, ap);
  if (d1 <= 0.0 && d2 <= 0.0) {
    return Closest(a, select(1u, 4u, swapAC));
  }
  // outside B
  let bp = -inB;
  let d3 = dotj(ab, bp);
  let d4 = dotj(ac, bp);
  if (d3 >= 0.0 && d4 <= d3) {
    return Closest(inB, 2u);
  }
  // edge region of AB
  if (d1 * d4 <= d3 * d2 && d1 >= 0.0 && d3 <= 0.0) {
    let v = d1 / (d1 - d3);
    return Closest(a + v * ab, select(3u, 6u, swapAC));
  }
  // vertex region outside C
  let cp = -c;
  let d5 = dotj(ab, cp);
  let d6 = dotj(ac, cp);
  if (d6 >= 0.0 && d5 <= d6) {
    return Closest(c, select(4u, 1u, swapAC));
  }
  // edge region of AC
  if (d5 * d2 <= d1 * d6 && d2 >= 0.0 && d6 <= 0.0) {
    let w = d2 / (d2 - d6);
    return Closest(a + w * ac, 5u);
  }
  // edge region of BC
  let d4d3 = d4 - d3;
  let d5d6 = d5 - d6;
  if (d3 * d6 <= d5 * d4 && d4d3 >= 0.0 && d5d6 >= 0.0) {
    let w = d4d3 / (d4d3 + d5d6);
    return Closest(inB + w * (c - inB), select(6u, 3u, swapAC));
  }
  // inside the face: distance . normal / |normal|, more accurate than by barycentric coordinates
  return Closest(n * (dotj(a + inB + c, n) / (3.0 * nLenSq)), 7u);
}

// OriginOutsideOfTetrahedronPlanes: of ABC, ACD, ADB, BDC
fn originOutside(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> vec4<bool> {
  let ab = b - a;
  let ac = c - a;
  let ad = d - a;
  let bd = d - b;
  let bc = c - b;
  let abXac = crossPrecise(ab, ac);
  let acXad = crossPrecise(ac, ad);
  let adXab = crossPrecise(ad, ab);
  let bdXbc = crossPrecise(bd, bc);
  let signp = vec4<f32>(dotj(a, abXac), dotj(a, acXad), dotj(a, adXab), dotj(b, bdXbc));
  let signd = vec4<f32>(dotj(ad, abXac), dotj(ab, acXad), dotj(ac, adXab), -dotj(ab, bdXbc));
  let negative = (bitcast<vec4<u32>>(signd) >> vec4<u32>(31u)) != vec4<u32>(0u);
  if (!any(negative)) {
    return signp >= vec4<f32>(-FLT_EPSILON);
  }
  if (all(negative)) {
    return signp <= vec4<f32>(FLT_EPSILON);
  }
  return vec4<bool>(true);   // mixed signs, a degenerate tetrahedron
}

// GetClosestPointOnTetrahedron<MustIncludeD = true>
fn closestOnTetrahedron(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>, d: vec3<f32>) -> Closest {
  var best = Closest(vec3<f32>(0.0), 15u);
  var bestDistSq = FLT_MAX;
  let outside = originOutside(a, b, c, d);
  if (outside.x) {
    // (the closest feature includes d, so it is not in abc, and not the interior either: a stands in)
    best = Closest(a, 1u);
    bestDistSq = lengthSq(a);
  }
  if (outside.y) {
    let q = closestOnTriangle(a, c, d);
    let distSq = lengthSq(q.p);
    if (distSq < bestDistSq) {
      bestDistSq = distSq;
      best = Closest(q.p, (q.bits & 1u) + ((q.bits & 6u) << 1u));
    }
  }
  if (outside.z) {
    let q = closestOnTriangle(a, b, d);
    let distSq = lengthSq(q.p);
    if (distSq < bestDistSq) {
      bestDistSq = distSq;
      best = Closest(q.p, (q.bits & 3u) + ((q.bits & 4u) << 1u));
    }
  }
  if (outside.w) {
    let q = closestOnTriangle(b, c, d);
    let distSq = lengthSq(q.p);
    if (distSq < bestDistSq) {
      best = Closest(q.p, q.bits << 1u);
    }
  }
  return best;
}

// PointCloudSupport::GetSupport over the hull's vertices: the largest dot, the first on ties
fn hullSupport(offset: i32, count: i32, dir: vec3<f32>) -> vec3<f32> {
  var bestDot = -FLT_MAX;
  var best = vec3<f32>(0.0);
  for (var i = 0; i < count; i++) {
    let p = vertices[offset + i].xyz;
    let d = dotj(p, dir);
    if (d > bestDot) {
      bestDot = d;
      best = p;
    }
  }
  return best;
}

// GetClosestPoints(hull A in its frame, hull B through bToA): the squared distance (0: overlap, FLT_MAX: further than
// maxDistSq), v (A towards B) and the closest points, in A's frame
struct GjkResult { distSq: f32, v: vec3<f32>, pointA: vec3<f32>, pointB: vec3<f32> }
fn gjkClosestPoints(hullA: ConvexPolyhedron, hullB: ConvexPolyhedron, bToA: Mat44, tolerance: f32, maxDistSq: f32,
                    v0: vec3<f32>) -> GjkResult {
  var y: array<vec3<f32>, 4>;
  var p: array<vec3<f32>, 4>;
  var q: array<vec3<f32>, 4>;
  var numPoints = 0;
  var v = v0;
  var vLenSq = lengthSq(v);
  var prevVLenSq = FLT_MAX;
  let toleranceSq = tolerance * tolerance;
  // (CUDA's loop has no bound: every pass shortens v or ends it. A bound here, so that no driver can hang on it.)
  for (var iteration = 0; iteration < 64; iteration++) {
    let sp = hullSupport(hullA.vertexOffset, hullA.numVertices, v);
    let sq = mulPoint(bToA, hullSupport(hullB.vertexOffset, hullB.numVertices, mul3x3T(bToA, -v)));
    let w = sp - sq;
    let d = dotj(v, w);
    if (d < 0.0 && d * d > vLenSq * maxDistSq) {
      return GjkResult(FLT_MAX, v, vec3<f32>(0.0), vec3<f32>(0.0));
    }
    y[numPoints] = w;
    p[numPoints] = sp;
    q[numPoints] = sq;
    numPoints++;
    var c: Closest;
    switch (numPoints) {
      case 1: { c = Closest(y[0], 1u); }
      case 2: { c = closestOnLine(y[0], y[1]); }
      case 3: { c = closestOnTriangle(y[0], y[1], y[2]); }
      default: { c = closestOnTetrahedron(y[0], y[1], y[2], y[3]); }
    }
    let lenSq = lengthSq(c.p);
    if (!(lenSq < prevVLenSq)) {
      numPoints--;   // undo the last point: no better match found
      break;
    }
    v = c.p;
    vLenSq = lenSq;
    if (c.bits == 15u) {
      vLenSq = 0.0;
      break;
    }
    // UpdatePointSetYPQ
    var kept = 0;
    for (var i = 0; i < numPoints; i++) {
      if ((c.bits & (1u << u32(i))) != 0u) {
        y[kept] = y[i];
        p[kept] = p[i];
        q[kept] = q[i];
        kept++;
      }
    }
    numPoints = kept;
    var maxYLenSq = lengthSq(y[0]);
    for (var i = 1; i < numPoints; i++) {
      maxYLenSq = max(maxYLenSq, lengthSq(y[i]));
    }
    if (vLenSq <= toleranceSq || vLenSq <= FLT_EPSILON * maxYLenSq) {
      vLenSq = 0.0;
      break;
    }
    v = -v;
    if (prevVLenSq - vLenSq <= FLT_EPSILON * prevVLenSq) {
      break;   // v is a separating axis
    }
    prevVLenSq = vLenSq;
  }
  var r = GjkResult(vLenSq, v, p[0], q[0]);
  if (numPoints == 2) {
    let uv = baryLine(y[0], y[1]);
    r.pointA = uv.x * p[0] + uv.y * p[1];
    r.pointB = uv.x * q[0] + uv.y * q[1];
  } else if (numPoints == 3) {
    let b = baryTriangle(y[0], y[1], y[2]);
    r.pointA = b.x * p[0] + b.y * p[1] + b.z * p[2];
    r.pointB = b.x * q[0] + b.y * q[1] + b.z * q[2];
  }
  return r;
}

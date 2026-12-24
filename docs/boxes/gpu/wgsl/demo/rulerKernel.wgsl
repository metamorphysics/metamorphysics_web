// NOT A CUDA KERNEL: the demo's ruler, after every step - the overlap of every two boxes the broadphase paired (they are
// closer than 20 mm or more), by the separating axis test of two boxes (all 15 axes) at their final poses, relative to
// each other; the engine's own contacts are not used. ruler[0], [1]: this step's largest (below 0: the closest
// distance) of any pair, and of box 16 with box 12; ruler[2], [3]: the largest of all steps so far; ruler[4]: the steps
// with an overlap. In units of 2^-30 m.
fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
struct Box { c: vec3<f32>, h: vec3<f32>, a: array<vec3<f32>, 3> }
fn box(b: i32, origin: vec3<f32>) -> Box {
  let q = normalize(bodies[b].quat);
  return Box(bodies[b].pos.xyz - origin, localAabbs[bodies[b].collidableIdx].mx,
             array<vec3<f32>, 3>(turn(q, vec3<f32>(1.0, 0.0, 0.0)), turn(q, vec3<f32>(0.0, 1.0, 0.0)), turn(q, vec3<f32>(0.0, 0.0, 1.0))));
}
fn along(n: vec3<f32>, A: Box, B: Box) -> f32 {
  var reach = -abs(dot(B.c - A.c, n));
  for (var i = 0; i < 3; i++) {
    reach += A.h[i] * abs(dot(A.a[i], n)) + B.h[i] * abs(dot(B.a[i], n));
  }
  return reach;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = i32(gid.x);
  if (i >= P.capacity || i >= numPairs[0]) {
    return;
  }
  let a = min(pairs[i].x, pairs[i].y);
  let b = max(pairs[i].x, pairs[i].y);
  let boxA = select((a - 1) % 20 - 1, -1, a == 0);   // (which box of its pallet; -1: a pallet, the floor)
  let boxB = (b - 1) % 20 - 1;
  let held = (bodyProps[a].flags | bodyProps[b].flags) & BODY_FLAG_DISABLED;
  // (box 16 is measured already while it is held above box 12, once every box before it is released)
  let two = boxA == 12 && boxB == 16 && b == a + 4 && (bodyProps[max(b - 1, 0)].flags & BODY_FLAG_DISABLED) == 0u;
  if ((boxA < 0 && boxB < 0) || (held != 0u && !two)) {
    return;
  }
  let A = box(a, bodies[a].pos.xyz);
  let B = box(b, bodies[a].pos.xyz);
  var least = 1e30;
  for (var k = 0; k < 3; k++) {
    least = min(least, min(along(A.a[k], A, B), along(B.a[k], A, B)));
  }
  for (var k = 0; k < 9; k++) {
    let n = cross(A.a[k / 3], B.a[k % 3]);
    let l = length(n);
    if (l > 1e-4) {   // (parallel edges: the faces' axes do)
      least = min(least, along(n / l, A, B));
    }
  }
  let units = i32(clamp(least, -1.5, 1.5) * 1073741824.0);
  if (two) {
    atomicMax(&ruler[1], units);
    atomicMax(&ruler[3], units);
  }
  if (held == 0u) {
    atomicMax(&ruler[0], units);
    atomicMax(&ruler[2], units);
  }
}

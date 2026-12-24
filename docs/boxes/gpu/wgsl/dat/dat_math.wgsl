// Divide and truncate's device math (rigidbody/kernels/dat_math_cuda.cuh), function for function: vec3 and quaternion
// formulas term by term, min/max as a < b ? a : b. (The CUDA kernels are built without fused multiply-adds; a WebGPU
// driver may fuse, so results agree to rounding, not bit for bit.)
const EXCESS_TOL: f32 = 1.0e-6;             // [m] a vertex this far across its plane counts
const EXCESS_SCALE: f32 = 17179869184.0;    // 2^34: an excess [m] (at most 0.2) as the high word of a key
const BISECTIONS: i32 = 16;

fn d3(a: vec3<f32>, b: vec3<f32>) -> f32 { return a.x * b.x + a.y * b.y + a.z * b.z; }
fn len3(a: vec3<f32>) -> f32 { return sqrt(d3(a, a)); }
fn cr3(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
fn norm3(a: vec3<f32>) -> vec3<f32> {
  let l = len3(a);
  if (l > 0.0) {
    return a / l;
  }
  return vec3<f32>(0.0);
}
fn mn(a: f32, b: f32) -> f32 { return select(b, a, a < b); }
fn mx(a: f32, b: f32) -> f32 { return select(b, a, a > b); }
fn clampf(x: f32, lo: f32, hi: f32) -> f32 { return mn(mx(lo, x), hi); }

fn qmul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(a.w * b.x + b.w * a.x + a.y * b.z - b.y * a.z, a.w * b.y + b.w * a.y + a.z * b.x - b.z * a.x,
                   a.w * b.z + b.w * a.z + a.x * b.y - b.x * a.y, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}
fn qinverse(q: vec4<f32>) -> vec4<f32> { return vec4<f32>(-q.x, -q.y, -q.z, q.w); }
fn qnormalize(q: vec4<f32>) -> vec4<f32> {
  let l = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (l > 0.0) {
    return q * (1.0 / l);
  }
  return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
fn qrotate(q: vec4<f32>, x: vec3<f32>) -> vec3<f32> {
  let c = 2.0 * q.w * q.w - 1.0;
  let d = 2.0 * (q.x * x.x + q.y * x.y + q.z * x.z);
  return vec3<f32>(x.x * c + q.x * d + (q.y * x.z - q.z * x.y) * q.w * 2.0,
                   x.y * c + q.y * d + (q.z * x.x - q.x * x.z) * q.w * 2.0,
                   x.z * c + q.z * d + (q.x * x.y - q.y * x.x) * q.w * 2.0);
}
fn qFromAxisAngle(axis: vec3<f32>, angle: f32) -> vec4<f32> {
  let half = angle * 0.5;
  return vec4<f32>(axis * sin(half), cos(half));
}

struct Turn { axis: vec3<f32>, angle: f32 }
// World-frame shortest-arc rotation from q0 to q1: its angle and unit axis.
fn rotationDelta(q0: vec4<f32>, q1: vec4<f32>) -> Turn {
  let r = qnormalize(qmul(q1, qinverse(q0)));
  var v = r.xyz;
  var w = r.w;
  if (w < 0.0) {
    v = -v;
    w = -w;
  }
  let s = len3(v);
  if (s < 1.0e-12) {
    return Turn(vec3<f32>(0.0, 0.0, 1.0), 0.0);
  }
  return Turn(v / s, 2.0 * atan2(s, w));
}

// A body point at r0 from the centre of mass c0 at the step's start, a fraction t into the step (Eq. 18).
fn trajectory(t: f32, c0: vec3<f32>, dx: vec3<f32>, turn: Turn, r0: vec3<f32>) -> vec3<f32> {
  let ta = t * turn.angle;
  let par = turn.axis * d3(turn.axis, r0);
  let perp = r0 - par;
  return c0 + t * dx + par + cos(ta) * perp + sin(ta) * cr3(turn.axis, r0);
}

// The fraction of the step a vertex may take with dot(n, x) staying at most `limit` - or, already past it, at most
// where it started: the first crossing sampled, bisected, times gamma (Alg. 1).
fn vertexTruncation(n: vec3<f32>, limit: f32, c0: vec3<f32>, dx: vec3<f32>, turn: Turn, r0: vec3<f32>, samples: i32,
                    gamma: f32) -> f32 {
  let s0 = d3(n, c0 + r0) - limit;
  let allowed = mx(s0, 0.0);
  if (s0 + len3(dx) + abs(turn.angle) * len3(r0) <= allowed) {
    return 1.0;
  }
  var lo = 0.0;
  var hi = 1.0;
  var crossed = false;
  for (var k = 0; k < samples; k++) {
    let tk = f32(k + 1) / f32(samples);
    if (d3(n, trajectory(tk, c0, dx, turn, r0)) - limit > allowed) {
      lo = f32(k) / f32(samples);
      hi = tk;
      crossed = true;
      break;
    }
  }
  if (!crossed) {
    return 1.0;
  }
  for (var j = 0; j < BISECTIONS; j++) {
    let mid = 0.5 * (lo + hi);
    if (d3(n, trajectory(mid, c0, dx, turn, r0)) - limit > allowed) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  return clampf(gamma * lo, 0.0, 1.0);
}

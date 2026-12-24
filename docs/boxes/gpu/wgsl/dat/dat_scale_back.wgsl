// dat_math_cuda.cuh: scaleBack - the paper's truncation of a body's step: t, whether the isotropic bound held it, and
// the pose.
struct Truncated { t: f32, held: bool, p: vec3<f32>, q: vec4<f32> }
fn scaleBack(b: i32, isotropic: f32) -> Truncated {
  let dx = bodies[b].pos.xyz - pos0[b].xyz;
  let turn = rotationDelta(quat0[b], bodies[b].quat);
  var r: Truncated;
  r.t = bodyT[b];
  r.held = false;
  if (isotropic > 0.0) {   // pairs beyond the reach: no point moves farther than this
    let bound = len3(dx) + abs(turn.angle) * radius[b];
    if (bound > isotropic && isotropic / bound < r.t) {
      r.t = isotropic / bound;
      r.held = true;
    }
  }
  r.p = pos0[b].xyz + r.t * dx;
  r.q = qnormalize(qmul(qFromAxisAngle(turn.axis, r.t * turn.angle), quat0[b]));
  return r;
}

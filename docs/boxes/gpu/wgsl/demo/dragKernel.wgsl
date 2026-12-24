#include "pgs/pgs_common.wgsl"
// NOT A CUDA KERNEL: the dragged box's spring, once a sub-step after the velocities' integration, on the device so that
// it follows the box within the step: a damped spring (w = 2 pi 4 Hz, damping 1.6 w) from the box's centre to where the
// finger wants it, as an implicit velocity update, with the push it gives limited - the damping too, so that the box
// keeps up with the finger. The box's rotation is locked by allowedDofs. drag[0]: the point under the finger; drag[1]:
// where the box is held, in its frame; drag[2]: the body, and the most it lifts, pulls sideways and presses down [m/s^2].
const W: f32 = 25.132741;   // 2 pi 4
const GRAVITY: f32 = 9.81;
fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

@compute @workgroup_size(1)
fn main() {
  let b = i32(drag[2].x);
  if (b <= 0) {
    return;
  }
  let stretch = drag[0].xyz - (bodies[b].pos.xyz + states[b].dp.xyz + turn(bodies[b].quat, drag[1].xyz));
  // (it takes the box's weight only as it lifts it: pulled sideways, the box rubs on what it stands on)
  let weight = vec3<f32>(0.0, 0.0, GRAVITY * clamp(stretch.z / 0.02, 0.0, 1.0));
  let v = states[b].v.xyz;
  let wanted = (v + P.h * (W * W * stretch + weight)) / (1.0 + P.h * 1.6 * W + P.h * P.h * W * W);
  var push = (wanted - v) / P.h;
  let sideways = length(push.xy);
  push = vec3<f32>(push.xy * min(1.0, drag[2].z / max(sideways, 1e-6)), clamp(push.z, -drag[2].w, GRAVITY + drag[2].y));
  states[b].v = vec4<f32>(v + P.h * push, 0.0);
}

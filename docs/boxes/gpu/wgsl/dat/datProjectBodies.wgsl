// dat_kernels_cuda.cu: datProjectBodies - a body across a plane is moved back along its normal by the excess; its
// linear velocity into the plane goes. (Left out: the projector with rotation.)
#include "dat/dat_math.wgsl"
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = i32(gid.x);
  if (b >= P.numBodies || (notNull(5u) && counters[P.gate_off] <= 0)) {   // (gated: a pass the device skips)
    return;
  }
  let key = bodyKey[b];
  if (key.x == 0u && key.y == 0u) {
    return;
  }
  let i = i32(key.x);
  let n = planeN[i].xyz;
  candPos[b] = vec4<f32>(candPos[b].xyz - excess[i] * n, candPos[b].w);
  let vel = candVel[b].xyz;
  let vn = d3(vel, n);
  if (vn > 0.0) {
    candVel[b] = vec4<f32>(vel - vn * n, candVel[b].w);
  }
  projected[b] = 1;
  bodyKey[b] = vec2<u32>(0u, 0u);
}

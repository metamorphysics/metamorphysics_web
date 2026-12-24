// dat_kernels_cuda.cu: datStartCandidates - each round, every body not fallen back starts from the solver's pose and
// velocity. (Left out: candAngVel, the projector with rotation.)
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = i32(gid.x);
  if (b >= P.numBodies || (notNull(3u) && counters[P.gate_off] <= 0)) {   // (gated: a round the device skips)
    return;
  }
  bodyKey[b] = vec2<u32>(0u, 0u);
  projected[b] = 0;
  if (fallback_[b] != 0) {
    return;
  }
  candPos[b] = bodies[b].pos;
  candQuat[b] = bodies[b].quat;
  candVel[b] = bodies[b].linVel;
}

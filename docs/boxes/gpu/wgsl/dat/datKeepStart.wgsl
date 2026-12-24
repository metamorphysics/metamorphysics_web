// dat_kernels_cuda.cu: datKeepStart - the step's start pose of every body.
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = i32(gid.x);
  if (b >= P.numBodies) {
    return;
  }
  pos0[b] = bodies[b].pos;
  quat0[b] = bodies[b].quat;
  bodyT[b] = 1.0;
}

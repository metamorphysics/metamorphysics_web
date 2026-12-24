// shared/collidable.h's B4_CU_SPECULATIVE_FROM_DEVICE and B4_CU_SPECULATIVE_FOR_PAIR, for a kernel whose
// b4_cuSpeculative argument is `spec` with its convexBodies bound (kernel.embedded). CUDA changes its by-value copy of
// spec.convex; the WGSL keeps that copy in specConvex. (spec.convexGpu, a reach set on the device, is not supported:
// the port's host never sets it.)

var<private> specConvex: f32;

// (a pointer in a value argument is null when both its words are 0)
fn specConvexBodiesSet() -> bool { return (P.spec_convexBodies_lo | P.spec_convexBodies_hi) != 0u; }

fn speculativeFromDevice() { specConvex = P.spec_convex; }

// b4_cuOwnReach: NaN for the world's. (NaN tested on the bits: WGSL may assume there are no NaNs.)
fn ownReach(own: f32, world: f32) -> f32 {
  let isNan = (bitcast<u32>(own) & 0x7fffffffu) > 0x7f800000u;
  return select(own, world, isNan);
}

// B4_CU_SPECULATIVE_FOR_PAIR
fn speculativeForPair(a: i32, b: i32) {
  if (specConvexBodiesSet()) {
    let reachA = ownReach(convexBodies[a], specConvex);
    let reachB = ownReach(convexBodies[b], specConvex);
    specConvex = select(0.5 * (reachA + reachB), 0.0, reachA < 0.0 || reachB < 0.0);
  }
}

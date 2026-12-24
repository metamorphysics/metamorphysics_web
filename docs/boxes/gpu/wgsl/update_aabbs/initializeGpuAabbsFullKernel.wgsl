// update_aabbs_kernel_cuda.cu: initializeGpuAabbsFullKernel, with collision/narrow_phase/shared/update_aabbs.h's b4_cuComputeWorldAabb.
#include "narrowphase/speculative.wgsl"

fn computeWorldAabb(bodyId: i32) {
  let body = gBodies[bodyId];
  let collidableIndex = body.collidableIdx;
  let shapeIndex = collidables[collidableIndex].shapeIndex;
  if (shapeIndex >= 0) {
    let localAabb = plocalShapeAABB[collidableIndex];
    // (a shape's reaches its speculative contacts; a plane's is unbounded)
    let shapeType = collidables[collidableIndex].shapeType;
    var margin = specConvex;      // B4_CU_BODY_REACH
    if (specConvexBodiesSet()) {
      margin = max(ownReach(convexBodies[bodyId], specConvex), 0.0);
    }
    if (shapeType == SHAPE_SPHERE || shapeType == SHAPE_CAPSULE) {
      margin = P.spec_sphere;
    } else if (shapeType == SHAPE_PLANE) {
      margin = 0.0;
    }
    let w = transformAabb2(vec4<f32>(localAabb.mn, 0.0), vec4<f32>(localAabb.mx, 0.0), 0.0, body.pos, body.quat);
    var worldAabb: Aabb;
    worldAabb.mn = w.mn.xyz - vec3<f32>(margin, margin, margin);
    worldAabb.mx = w.mx.xyz + vec3<f32>(margin, margin, margin);
    worldAabb.minIndex = bodyId;
    worldAabb.maxIndex = select(1, 0, body.invMass == 0.0);
    pAABB[bodyId] = worldAabb;
  }
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  speculativeFromDevice();
  let nodeID = i32(gid.x);
  if (nodeID < P.numNodes) {
    computeWorldAabb(nodeID);
  }
}

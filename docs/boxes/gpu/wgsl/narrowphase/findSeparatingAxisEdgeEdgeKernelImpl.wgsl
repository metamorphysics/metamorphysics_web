// b4_SatCUDA.cu: findSeparatingAxisEdgeEdgeKernelImpl - for a pair findSeparatingAxisVertexFaceKernelImpl left
// overlapping (hasSeparatingAxis 1), the cross products of the hulls' unique edges as well, every one of them:
// hasSeparatingAxis 0 (apart), 1 (overlapping), or 2 (an edge axis separates them: gjkSeparatedHullKernelImpl's).
// (Left out: the SAT cache, and the Gauss map test, which CUDA prefers for hulls of many edges: for two boxes it takes
// the cross products, as here. b4_cuGaussMapPreferred: 6 faces x 12 x 12 edges are more than 3 x 3 axes x 16.)
#include "narrowphase/np_common.wgsl"
#include "narrowphase/speculative.wgsl"
#include "narrowphase/project.wgsl"
#include "narrowphase/sat_edges.wgsl"

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  speculativeFromDevice();
  var numPairs = P.numPairs;
  if (notNull(13u)) {
    numPairs = gNumPairs[0];
  }
  let i = i32(gid.x);
  if (i < numPairs) {
    if (hasSeparatingAxis[i] == 1) {
      let bodyIndexA = pairs[i].x;
      let bodyIndexB = pairs[i].y;
      speculativeForPair(bodyIndexA, bodyIndexB);

      let collidableIndexA = rigidBodies[bodyIndexA].collidableIdx;
      let collidableIndexB = rigidBodies[bodyIndexB].collidableIdx;

      let shapeIndexA = collidables[collidableIndexA].shapeIndex;
      let shapeIndexB = collidables[collidableIndexB].shapeIndex;

      var dmin = dmins[i];

      var posA = rigidBodies[bodyIndexA].pos;
      posA.w = 0.0;
      var posB = rigidBodies[bodyIndexB].pos;
      posB.w = 0.0;
      let hullA = convexShapes[shapeIndexA];
      let hullB = convexShapes[shapeIndexB];
      let ornA = rigidBodies[bodyIndexA].quat;
      let c0 = transformPointc(hullA.localCenter, posA, ornA);
      let ornB = rigidBodies[bodyIndexB].quat;
      let c1 = transformPointc(hullB.localCenter, posB, ornB);
      let deltaC2 = c0 - c1;
      var sepNormal = separatingNormals[i];

      let sepEE = findSeparatingAxisEdgeEdge(hullA, hullB, posA, ornA, posB, ornB, deltaC2, &sepNormal, &dmin,
                                             specConvex);
      if (!sepEE) {
        hasSeparatingAxis[i] = 0;
      } else {
        hasSeparatingAxis[i] = select(1, 2, P.markSeparatedForGjk != 0 && specConvex > 0.0 && dmin < 0.0);
        separatingNormals[i] = sepNormal;
      }
    }
  }
}

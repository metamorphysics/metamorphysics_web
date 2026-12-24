// pgs_manifold_kernels_cuda.cu: prepareContactsKernel - constraint i from batched contact i (prepareManifold), and its
// entry in the next step's manifold cache (nextWarm, nextKeys, at the contact's slot). The previous step's WarmContacts/
// WarmImpulses are looked up through prevKeys, sorted. gCount: the count on the device (n is then a capacity), gNumPrev
// the previous step's (for numPrev). (64-bit keys are vec2<u32>, x the low word; helpers read the bindings by name, as
// WGSL has no storage pointer arguments. Left out: see pgs_params.wgsl.)
#include "pgs/pgs_params.wgsl"

// The lookup key of a contact's body pair. With sortedSlots it is the raw signed body fields - the key the determinism
// sort orders contacts by - so a table written in that order is sorted already; otherwise abs() as before.
fn pairKey(c: Contact4, sortedSlots: i32) -> vec2<u32> {
  var a = c.bodyAPtrAndSignBit;
  var b = c.bodyBPtrAndSignBit;
  if (sortedSlots == 0) {
    a = abs(a);
    b = abs(b);
  }
  return vec2<u32>(u32(b), u32(a));   // (a << 32) | b
}
// (unsigned long long's < and ==)
fn keyLess(a: vec2<u32>, b: vec2<u32>) -> bool { return a.y < b.y || (a.y == b.y && a.x < b.x); }
fn keyEqual(a: vec2<u32>, b: vec2<u32>) -> bool { return a.x == b.x && a.y == b.y; }

// (the table is in key order already: no prevOrder)
fn findWarmContact(key: vec2<u32>, childA: i32, childB: i32, numPrev: i32) -> i32 {
  var lo = 0;
  var hi = numPrev;
  while (lo < hi) {
    let mid = (lo + hi) >> 1u;
    if (keyLess(prevKeys[mid], key)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  for (var j = lo; j < numPrev && keyEqual(prevKeys[j], key); j++) {
    if (prevWarm[j].childA == childA && prevWarm[j].childB == childB) {
      return j;
    }
  }
  return -1;
}

// Manifold i's constraint, and its entry in the next step's manifold cache.
fn prepareManifold(i: i32, numPrev: i32) -> ContactConstraint {
  let c = contacts[i];
  let sortedSlots = P.sortedSlots;
  // Where this manifold is cached for the next step: its position in the determinism-sorted order (stamped before
  // batching), or just i.
  let slot = select(i, c.unused1, sortedSlots != 0);
  let a = abs(c.bodyAPtrAndSignBit);
  let b = abs(c.bodyBPtrAndSignBit);

  let mA = masses[a].invI[0].w;
  let mB = masses[b].invI[0].w;
  let iA = loadMat(masses[a].invI[0], masses[a].invI[1], masses[a].invI[2]);
  let iB = loadMat(masses[b].invI[0], masses[b].invI[1], masses[b].invI[2]);
  let posA = v3(bodies[a].pos);
  let posB = v3(bodies[b].pos);
  let qA = quat(bodies[a].quat);
  let qB = quat(bodies[b].quat);
  let vA = v3(states[a].v);
  let wA = v3(states[a].w);
  let vB = v3(states[b].v);
  let wB = v3(states[b].w);

  // The same body pair's manifold from the previous step.
  var prev = -1;
  if (numPrev > 0) {
    prev = findWarmContact(pairKey(c, sortedSlots), c.childIndexA, c.childIndexB, numPrev);
  }

  // The manifold this step solves: normal (A to B), anchors, separations.
  var normal: vec3<f32>;
  var pointCount: i32;
  var rAs: array<vec3<f32>, 4>;
  var rBs: array<vec3<f32>, 4>;
  var sep = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var normalImpulse = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var next: WarmContact;
  next.bodyA = a;
  next.bodyB = b;
  next.childA = c.childIndexA;
  next.childB = c.childIndexB;

  {
    // This step's manifold. Its normal is on B pointing to A; the solver's points from A to B.
    normal = -v3(c.worldNormalOnB);
    pointCount = min(max(i32(c.worldNormalOnB.w), 0), 4);
    for (var k = 0; k < 4; k++) {
      rAs[k] = vec3<f32>(0.0, 0.0, 0.0);
      rBs[k] = rAs[k];
      if (k >= pointCount) {
        continue;
      }
      sep[k] = c.worldPosB[k].w;  // signed separation, negative when overlapping
      // Points go half way between the surfaces (the narrowphase reports them on B), which keeps them in place when
      // the reference face swaps.
      let point = v3(c.worldPosB[k]) - (0.5 * sep[k]) * normal;
      rAs[k] = point - posA;
      rBs[k] = point - posB;
    }

    // Warm start the points from the previous manifold. Clipped points carry no feature id, so the nearest unclaimed
    // old anchor in A's frame is used.
    if (prev >= 0 && P.p_warmStartScale > 0.0) {
      let w = prevWarm[prev];
      // A flipped or swung normal means a different contact feature.
      if (dotv(v3(w.normal), normal) > 0.95) {
        let cachedQA = quat(w.cachedQA);
        let prevCount = min(max(i32(w.normal.w), 0), 4);
        // (the old anchors in A's frame, once for all the new points)
        var prevLocal: array<vec3<f32>, 4>;
        for (var j = 0; j < prevCount; j++) {
          prevLocal[j] = invRotate(cachedQA, v3(w.anchorA[j]));
        }
        var claimed = 0u;
        for (var k = 0; k < pointCount; k++) {
          let localPoint = invRotate(qA, rAs[k]);
          var best = -1;
          var bestD2 = P.p_warmStartTolerance2;
          for (var j = 0; j < prevCount; j++) {
            if ((claimed & (1u << u32(j))) != 0u) {
              continue;
            }
            let d = localPoint - prevLocal[j];
            let d2 = dotv(d, d);
            if (d2 < bestD2) {
              bestD2 = d2;
              best = j;
            }
          }
          if (best >= 0) {
            claimed |= 1u << u32(best);
            normalImpulse[k] = P.p_warmStartScale * prevImpulses[prev].normal[best];
          }
        }
      }
    }

    // Cache this manifold: its anchors, the separation it was built with, and the bodies' poses at the time.
    next.normal = f4(normal, f32(pointCount));
    for (var k = 0; k < 4; k++) {
      next.anchorA[k] = f4(rAs[k], sep[k]);
      next.anchorB[k] = f4(rBs[k], 0.0);
    }
    next.cachedQA = f4q(qA);
    next.cachedQB = f4q(qB);
    next.relativePosition = f4(invRotate(qA, posB - posA), 0.0);
    next.relativeRotation = f4q(mulQuat(conjugate(qA), qB));
  }

  let tangent1 = perp(normal);
  let tangent2 = crossv(tangent1, normal);

  // Friction and twist carry over whenever the pair was in contact last step.
  var frictionImpulse = vec2<f32>(0.0, 0.0);
  var twistImpulse = 0.0;
  if (prev >= 0 && P.p_warmStartScale > 0.0 && dotv(v3(prevWarm[prev].normal), normal) > 0.95) {
    let fi = v3(prevImpulses[prev].friction);
    frictionImpulse = vec2<f32>(P.p_warmStartScale * dotv(fi, tangent1), P.p_warmStartScale * dotv(fi, tangent2));
    twistImpulse = P.p_warmStartScale * prevImpulses[prev].friction.w;
  }
  next.frictionImpulse = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  nextWarm[slot] = next;
  if (sortedSlots != 0) {
    nextKeys[slot] = pairKey(c, 1);
  }

  // Material mixing: product of the friction coefficients, clamped as the PGS solver does; restitution takes the
  // larger.
  let friction = min(10.0, max(0.0, bodies[a].frictionCoeff * bodies[b].frictionCoeff));
  let restitution = max(bodies[a].restitutionCoeff, bodies[b].restitutionCoeff);
  let isStatic = (mA == 0.0 || mB == 0.0);

  var centerA = vec3<f32>(0.0, 0.0, 0.0);
  var centerB = centerA;
  var totalWeight = 0.0;
  let invTau = 1.0 / P.p_speculativeDistance;
  var baseSep = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var normalMass = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  var relVel = array<f32, 4>(0.0, 0.0, 0.0, 0.0);

  for (var k = 0; k < pointCount; k++) {
    let rA = rAs[k];
    let rB = rBs[k];
    // (the rest offset: the solver's surfaces are this far out, in every sweep; the recycling cache keeps the
    // geometric separation)
    let s = sep[k] - P.p_restOffset;
    baseSep[k] = s - dotv(rB - rA, normal);

    let rnA = crossv(rA, normal);
    let rnB = crossv(rB, normal);
    let kNormal = mA + mB + dotv(rnA, mulMV(iA, rnA)) + dotv(rnB, mulMV(iB, rnB));
    if (kNormal > 0.0) {
      normalMass[k] = 1.0 / kNormal;
    }

    let vrA = vA + crossv(wA, rA);
    let vrB = vB + crossv(wB, rB);
    relVel[k] = dotv(normal, vrB - vrA);

    let weight = min(max(2.0 - s * invTau, kMinFrictionWeight), 1.0);
    centerA = centerA + weight * rA;
    centerB = centerB + weight * rB;
    totalWeight += weight;
  }

  if (totalWeight > 0.0) {
    let invWeight = 1.0 / totalWeight;
    centerA = invWeight * centerA;
    centerB = invWeight * centerB;
  }

  var cc: ContactConstraint;
  let rtA1 = crossv(centerA, tangent1);
  let rtA2 = crossv(centerA, tangent2);
  let rtB1 = crossv(centerB, tangent1);
  let rtB2 = crossv(centerB, tangent2);
  let k00 = mA + mB + dotv(rtA1, mulMV(iA, rtA1)) + dotv(rtB1, mulMV(iB, rtB1));
  let k11 = mA + mB + dotv(rtA2, mulMV(iA, rtA2)) + dotv(rtB2, mulMV(iB, rtB2));
  let k01 = dotv(rtA1, mulMV(iA, rtA2)) + dotv(rtB1, mulMV(iB, rtB2));
  let det = k00 * k11 - k01 * k01;
  var invDet = 0.0;
  if (abs(det) > kTinyDet) {
    invDet = 1.0 / det;
  }
  // Inverse of the symmetric 2x2 K
  // a reduced manifold's points stand for its group's support points: their push weight (reduceManifolds)
  var pushWeight = 1.0;
  if (c.childIndexA >= kReducedChildFlag) {
    pushWeight = max(bitcast<f32>(c.unused2), 1.0);
  }
  cc.tangentMass = vec4<f32>(invDet * k11, -invDet * k01, invDet * k00, pushWeight);

  let kTwist = dotv(normal, mulMV(addMat(iA, iB), normal));
  var twistMass = 0.0;
  if (kTwist > 0.0) {
    twistMass = 1.0 / kTwist;
  }

  cc.normal = f4(normal, friction);
  cc.tangent1 = f4(tangent1, restitution);
  cc.tangent2 = f4(tangent2, twistMass);
  cc.centerA = f4(centerA, twistImpulse);
  cc.centerB = f4(centerB, 0.0);
  for (var k = 0; k < 4; k++) {
    let used = k < pointCount;
    cc.rA[k] = f4(select(vec3<f32>(0.0, 0.0, 0.0), rAs[k], used), baseSep[k]);
    cc.rB[k] = f4(select(vec3<f32>(0.0, 0.0, 0.0), rBs[k], used), normalMass[k]);
  }
  cc.normalImpulse = vec4<f32>(normalImpulse[0], normalImpulse[1], normalImpulse[2], normalImpulse[3]);
  cc.totalNormalImpulse = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  cc.relativeVelocity = vec4<f32>(relVel[0], relVel[1], relVel[2], relVel[3]);
  var lever = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  for (var k = 0; k < 4; k++) {
    let d = rAs[k] - centerA;
    if (k < pointCount) {
      lever[k] = P.p_twistFriction * sqrt(dotv(d, d));
    }
  }
  cc.leverArm = vec4<f32>(lever[0], lever[1], lever[2], lever[3]);
  cc.restitutionImpulse = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  cc.friction = vec4<f32>(frictionImpulse.x, frictionImpulse.y, select(0.0, 1.0, isStatic), 0.0);
  cc.pushImpulse = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  cc.anchor = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  cc.anchorImpulse = cc.anchor;
  cc.bodyA = a;
  cc.bodyB = b;
  cc.pointCount = pointCount;
  cc.batch = c.batchIdx;
  return cc;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  var n = P.n;
  if (notNull(15u)) {
    n = min(n, gCount[0]);
  }
  var numPrev = P.numPrev;
  if (notNull(16u)) {
    numPrev = gNumPrev[0];
  }
  let i = i32(gid.x);
  if (i >= n) {
    return;
  }
  constraints[i] = prepareManifold(i, numPrev);
}

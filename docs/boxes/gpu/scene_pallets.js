// The box example's scene (bullet4_boxstack.cpp): pallets of 19 boxes on a floor, z up, in the layout of Bullet 4's
// buffers. Body 0 is the floor; pallet p is body 1 + 20 p, its boxes 2 + 20 p + k.
import { BOXES } from './scene_state.js';

export { BOXES };
export const PITCH = [1.6, 1.4], DECK = [0.4, 0.3, 0.072], DROP = 0.03, FRICTION = 0.6;
export const IMPACT_STEP = 4020;   // (the state in scene_state.js: 16.75 s, 0.25 s before box 16's release)
export const bodyOf = (pallet, box) => 2 + 20 * pallet + box;

// A box's hull as b4_BuildConvexHullCUDA makes it
function hull(h) {
  const corners = [[1, 1, 1], [1, 1, -1], [-1, 1, 1], [1, -1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]];
  const normals = [[-0, -1, -0], [-1, -0, -0], [-0, -0, -1], [1, 0, 0], [0, 0, 1], [0, 1, 0]];
  const indices = [[3, 6, 7, 4], [2, 5, 7, 6], [1, 4, 7, 5], [0, 3, 4, 1], [0, 2, 6, 3], [0, 1, 5, 2]];
  return { h, vertices: corners.map((v) => [v[0] * h[0], v[1] * h[1], v[2] * h[2], 0]), indices,
    planes: normals.map((n) => [...n, -(Math.abs(n[0]) * h[0] + Math.abs(n[1]) * h[1] + Math.abs(n[2]) * h[2])]),
    uniqueEdges: [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0]] };
}

// side x side pallets: as they are just before the impact, or empty (every box held above its place)
export function buildPallets(side, impact = true) {
  const pallets = side * side, numBodies = 1 + pallets * 20;
  const floor = [3 + 0.5 * (side - 1) * PITCH[0], 3 + 0.5 * (side - 1) * PITCH[1], 0.5];
  const hulls = [hull(floor), hull(DECK), ...BOXES.map((b) => hull(b.half))], shapes = hulls.length;
  const view = (bytes) => new DataView(new ArrayBuffer(bytes));
  const floats = (v, at, list) => list.forEach((x, k) => v.setFloat32(at + 4 * k, x, true));
  const ints = (v, at, list) => list.forEach((x, k) => v.setInt32(at + 4 * k, x, true));

  const collidables = view(shapes * 16), localAabbs = view(shapes * 32), polyhedra = view(shapes * 96), faces = view(shapes * 6 * 32);
  const vertices = [], uniqueEdges = [], indices = [];
  hulls.forEach((u, c) => {
    ints(collidables, c * 16 + 8, [3, c]);
    floats(localAabbs, c * 32, u.h.map((x) => -x));
    floats(localAabbs, c * 32 + 16, u.h);
    ints(polyhedra, c * 96 + 68, [6 * c, 6, 8, vertices.length, uniqueEdges.length, 3, -1]);
    u.planes.forEach((plane, k) => {
      floats(faces, (6 * c + k) * 32, plane);
      ints(faces, (6 * c + k) * 32 + 16, [indices.length, 4]);
      indices.push(...u.indices[k]);
    });
    vertices.push(...u.vertices);
    uniqueEdges.push(...u.uniqueEdges);
  });

  const bodies = view(numBodies * 80), inertias = view(numBodies * 96), bodyProps = view(numBodies * 64), allAabbs = view(numBodies * 32);
  const radius = new Float32Array(numBodies), half = [], small = [], large = [];
  const add = (id, p, q, v, w, shape, mass, held) => {
    const b = id * 80, h = hulls[shape].h;
    floats(bodies, b, p); floats(bodies, b + 16, q); floats(bodies, b + 32, v); floats(bodies, b + 48, w);
    ints(bodies, b + 64, [shape]);
    floats(bodies, b + 68, [mass > 0 ? 1 / mass : 0, 0, Math.sqrt(FRICTION)]);   // (friction multiplied per pair)
    if (mass) for (let k = 0; k < 3; k++) {
      const y = h[(k + 1) % 3], z = h[(k + 2) % 3], inverse = 3 / (mass * (y * y + z * z));
      for (const m of [0, 48]) floats(inertias, id * 96 + m + 20 * k, [inverse]);
    }
    // b4_BodyProperties: gravity's factor and the dampings (negative: the solver's), the flags, the free axes
    floats(bodyProps, id * 64 + 28, [1]);
    ints(bodyProps, id * 64 + 32, [-1, -1, held ? 4 : 0, 63]);
    floats(bodyProps, id * 64 + 48, [1, -1, -1]);
    floats(allAabbs, id * 32, p.map((x, k) => x - h[k]));
    floats(allAabbs, id * 32 + 16, p.map((x, k) => x + h[k]));
    ints(allAabbs, id * 32 + 12, [id]); ints(allAabbs, id * 32 + 28, [id]);
    radius[id] = Math.hypot(...h);
    half[id] = h;
    (shape < 2 ? large : small).push(id);
  };
  const spot = (p) => [(p % side - 0.5 * (side - 1)) * PITCH[0], (Math.floor(p / side) - 0.5 * (side - 1)) * PITCH[1]];
  const still = [0, 0, 0];
  add(0, [0, 0, -0.5], [0, 0, 0, 1], still, still, 0, 0, false);
  for (let p = 0; p < pallets; p++) {
    const [x, y] = spot(p);
    add(1 + 20 * p, [x, y, DECK[2]], [0, 0, 0, 1], still, still, 1, 0, false);
    BOXES.forEach((b, k) => {
      const from = impact ? b : { p: [b.start[0], b.start[1], b.start[2]], q: [0, 0, 0, 1], v: still, w: still, out: 0 };
      add(bodyOf(p, k), [from.p[0] + x, from.p[1] + y, from.p[2]], from.q, from.v, from.w, 2 + k, b.mass, !from.out);
    });
  }

  // the solver's grid: cells of 1.6 m (wider than any three boxes in touch reach), an even power of two of them a side
  const cellsFor = (length) => { let c = 2; while (c < length / 1.6) c *= 2; return c; };
  const bytes = (v) => new Uint8Array(v.buffer);
  return {
    side, pallets, boxes: pallets * BOXES.length, numBodies, half, spot, floor,
    pairCapacity: Math.max(1024, 192 * pallets), contactCapacity: Math.max(512, 128 * pallets),
    solverCell: 1.6, solverGrid: [cellsFor(side * PITCH[0]), cellsFor(side * PITCH[1])],
    bodies: bytes(bodies), inertias: bytes(inertias), bodyProps: bytes(bodyProps), radius, collidables: bytes(collidables), localAabbs: bytes(localAabbs),
    convexPolyhedra: bytes(polyhedra), faces: bytes(faces), allAabbs: bytes(allAabbs), vertices: new Float32Array(vertices.flat()),
    uniqueEdges: new Float32Array(uniqueEdges.flat()), indices: new Int32Array(indices),
    smallMapping: new Int32Array(small), largeMapping: new Int32Array(large),
  };
}

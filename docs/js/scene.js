// The hill and everything on it (render.py): snow in tiles, pines, stones, gates, ramps, the finish; the duck; bunnies and
// presents; tracks, powder, snowfall, confetti; and the camera that follows.
import { GL, SUN } from "./gl.js";
import { LINKS } from "./core.js";

const wrap = (a) => a - 2 * Math.PI * Math.floor(a / (2 * Math.PI) + 0.5), clip = (x, a, b) => Math.min(b, Math.max(a, x));
const rotate = (q, o, v) => {                                      // q: x y z w at q[o]
  const x = q[o], y = q[o + 1], z = q[o + 2], w = q[o + 3], a = 2 * (y * v[2] - z * v[1]), b = 2 * (z * v[0] - x * v[2]), c = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * a + y * c - z * b, v[1] + w * b + z * a - x * c, v[2] + w * c + x * b - y * a];
};
const random = (seed) => { let s = seed >>> 0 || 1; return () => (s = Math.imul(s ^ s >>> 15, 2246822519) + 0x9e3779b9 >>> 0, (s ^ s >>> 13) >>> 0) / 4294967296; };
const normal = (r) => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283185 * r());

// a tile of snow: 10 m along the course, this many metres to each side of its middle line
const ROWS = 100, LONG = 10, SIDE = [], TILE_UV = 1.2 * 20;
for (const [from, to, step] of [[-11.2, -8.4, 0.7], [-8.4, -4.4, 0.5], [-4.4, -2.4, 0.2], [-2.4, 2.4, 0.1], [2.4, 4.4, 0.2], [4.4, 8.4, 0.5], [8.4, 11.21, 0.7]]) for (let d = from; d < to - 1e-6; d += step) SIDE.push(d);
const COLS = SIDE.length - 1, WIDE = COLS + 1, TALL = ROWS + 3;    // (a skirt before and after hides the seams)
const TILES = 13, BEHIND = 1, STRIDE = 20;
const TRACKS = 1200, FLAKES = 900, FALLING = 2400, PAPERS = 240;
const F32 = 5126, I8 = 5120, U8 = 5121, U16 = 5123;

export class Scene {
  constructor(canvas, models, info) {
    this.gl = new GL(canvas);
    const { gl } = this, { g } = gl;
    this.info = info.meshes;
    const nv = info.vertices;
    this.vertices = gl.buffer(new Uint8Array(models, 0, 20 * nv));
    this.indices = gl.buffer(new Uint32Array(models.slice(20 * nv)), false, g.ELEMENT_ARRAY_BUFFER);
    const mesh = [this.vertices, [[0, 3, F32, false, 20, 0], [1, 4, I8, true, 20, 12], [2, 4, U8, true, 20, 16]]];
    this.duck = gl.array([mesh], this.indices);
    this.alive = gl.buffer(32 * 64, true);
    const inst = (b) => [b, [[3, 4, F32, false, 32, 0, 1], [4, 3, F32, false, 32, 16, 1], [5, 4, U8, true, 32, 28, 1]]];
    this.still = null; this.withStill = (b) => gl.array([mesh, inst(b)], this.indices);
    this.living = this.withStill(this.alive); this.livingData = new ArrayBuffer(32 * 64);
    this.snowIndices();
    this.snowTexture();
    this.mountains();
    this.tracks = new Float32Array(8 * TRACKS); this.trackBuffer = gl.buffer(this.tracks, true);
    this.trackArray = gl.array([[this.trackBuffer, [[0, 4, F32, false, 32, 0, 1], [1, 4, F32, false, 32, 16, 1]]]]);
    this.flakes = new Float32Array(4 * FLAKES); this.flakeBuffer = gl.buffer(this.flakes, true);
    this.flakeArray = gl.array([[this.flakeBuffer, [[0, 4, F32, false, 16, 0]]]]);
    this.flakeV = new Float32Array(4 * FLAKES); this.flakeNext = 0;                       // velocity, age
    const r = random(4), fall = new Float32Array(7 * FALLING), paper = new ArrayBuffer(20 * PAPERS), pf = new Float32Array(paper), pc = new Uint8Array(paper);
    this.flakeSize = Float32Array.from({ length: FLAKES }, () => 0.0026 + 0.0070 * r() ** 2);
    for (let i = 0; i < FALLING; ++i) fall.set([r(), r(), r(), 0.004 + 0.008 * r() ** 2, 0.25 * normal(r), 0.25 * normal(r), -0.6 - 0.4 * r()], 7 * i);
    this.fallArray = gl.array([[gl.buffer(fall), [[0, 4, F32, false, 28, 0], [1, 3, F32, false, 28, 16]]]]);
    const colors = [[255, 38, 51], [255, 191, 26], [51, 179, 77], [51, 128, 255], [255, 115, 191], [255, 128, 26]];
    for (let i = 0; i < PAPERS; ++i) { pf.set([1.6 * normal(r), 1.6 * normal(r), 1.5 + 3.5 * r(), 0.011 + 0.011 * r()], 5 * i); pc.set([...colors[i % 6], 255], 20 * i + 16); }
    this.paperArray = gl.array([[gl.buffer(paper), [[0, 4, F32, false, 20, 0], [1, 4, U8, true, 20, 16]]]]);
    this.rects = 0; this.rectBuffer = gl.buffer(20 * 12000, true);
    this.rectArray = gl.array([[this.rectBuffer, [[0, 4, F32, false, 20, 0, 1], [1, 4, U8, true, 20, 16, 1]]]]);
    this.random = random(0);
    this.q = new Float32Array(72); this.p = new Float32Array(54);
    this.clear();
  }

  // ---- the hill -------------------------------------------------------------------------------------------------------
  snowIndices() {                                // three levels of detail over the same vertices
    const { gl } = this, all = [];
    this.level = [];
    for (const s of [1, 2, 4]) {
      const rows = [0]; for (let k = 1; k <= ROWS + 1; k += s) rows.push(k);
      if (rows[rows.length - 1] !== ROWS + 1) rows.push(ROWS + 1);
      rows.push(ROWS + 2);
      const first = all.length;
      for (let r = 0; r + 1 < rows.length; ++r) for (let c = 0; c < COLS; c += s) {
        const a = rows[r] * WIDE + c, b = rows[r + 1] * WIDE + c, e = Math.min(c + s, COLS) - c;
        all.push(a, b, b + e, a, b + e, a + e);
      }
      this.level.push([first, all.length - first]);
    }
    this.snowIndex = gl.buffer(new Uint16Array(all), false, gl.g.ELEMENT_ARRAY_BUFFER);
    this.tiles = Array.from({ length: TILES }, () => ({ i: null, buffer: gl.buffer(WIDE * TALL * STRIDE, true) }));
    for (const t of this.tiles) t.array = gl.array([[t.buffer, this.snowLayout()]], this.snowIndex);
    this.tileData = new ArrayBuffer(WIDE * TALL * STRIDE);
  }
  snowLayout() { return [[0, 3, F32, false, STRIDE, 0], [1, 4, I8, true, STRIDE, 12], [2, 2, U16, true, STRIDE, 16]]; }

  newHill(hill) {
    const { gl } = this, { g } = gl;
    this.hill = hill;
    for (const t of this.tiles) t.i = null;
    this.building = null;
    const along = this.along = new Float64Array(Math.ceil((hill.length + 60) / LONG) + 3);        // the course's length up to each tile
    for (let i = 1; i < along.length; ++i) { let s = 0; for (let k = 0; k < 20; ++k) { const d = hill.course((i - 2) * LONG + (k + 0.5) * 0.5)[1]; s += 0.5 * Math.sqrt(1 + d * d); } along[i] = along[i - 1] + s; }
    this.last = Math.floor((hill.length + 30) / LONG);
    const r = random(hill.seed + 1), lists = { pine: [], stone: [], box: [] }, end = hill.length;
    const put = (what, x, y, z, yaw, size, tint = [1, 1, 1]) => lists[what].push([x, y, z, yaw, ...size, tint]);
    for (let i = Math.ceil(-10 / 0.9); i < (end + 40) / 0.9; ++i) for (const side of [-1, 1]) {
      const q = hill.pine(i, side), t = 0.85 + 0.2 * (((i * 2 + side) % 3 + 3) % 3);
      if (q) put("pine", q[0], q[1], hill.height(q[0], q[1]) - 0.03, 6.28 * r(), [q[2], q[2], 1.25 * q[2]], [t / 1.25, t / 1.25, t / 1.25]);
    }
    for (const q of lists.pine) q[7] = q[7].map((x) => Math.min(1, x));
    for (let i = 0; i <= end / 2; ++i) for (const j of [0, 1]) {
      const q = hill.stone(i, j);
      if (q) put("stone", q[0], q[1], hill.height(q[0], q[1]) + 0.2 * q[2], 6.28 * r(), [q[2], q[2], q[2]]);
    }
    for (let i = 0; i <= end / 5; ++i) {
      const q = hill.gate(i);
      if (!q) continue;
      const [x, y, c, s, half] = q, color = (i >> 1) % 2 ? [0.08, 0.25, 0.85] : [0.88, 0.07, 0.10], yaw = Math.atan2(s, c);
      for (const side of [-1, 1]) {
        const at = (w) => [x - side * w * s, y + side * w * c], a = at(half + 0.02), b = at(half + 0.12), z = hill.height(...a);
        put("box", ...a, z + 0.27, yaw, [0.010, 0.010, 0.29], color);
        put("box", ...b, z + 0.46, yaw, [0.004, 0.10, 0.075], color);
      }
    }
    this.ramps = [];
    for (let cell = -1; cell <= this.last; ++cell) {
      const [x, y, c, s, high] = hill.kicker(cell);
      if (!(high > 0.05)) continue;
      this.ramps.push(cell);
      for (const side of [-1.05, 1.05]) {
        const a = x + 1.55 * c - side * s, b = y + 1.55 * s + side * c, z = hill.height(a, b);
        put("box", a, b, z + 0.17, 0, [0.005, 0.005, 0.17], [0.25, 0.27, 0.30]);
        put("box", a, b - 0.045, z + 0.30, 0, [0.002, 0.045, 0.03], [1.0, 0.45, 0.05]);
      }
    }
    const yc = hill.course(end)[0], z = [-2.6, 2.6].map((d) => hill.height(end, yc + d)), top = Math.max(...z) + 0.75, red = [0.85, 0.08, 0.10];
    [-2.6, 2.6].forEach((d, k) => put("box", end, yc + d, (z[k] + top) / 2, 0, [0.03, 0.03, (top - z[k]) / 2], red));
    for (let k = 0; k < 26; ++k) for (const row of [0, 1]) put("box", end, yc - 2.5 + 0.2 * k, top - 0.06 - 0.12 * row, 0, [0.015, 0.1, 0.06], (k + row) % 2 ? [1, 1, 1] : red);
    // instances, by kind and then by x, so that what is near is one stretch of them
    const n = Object.values(lists).reduce((a, l) => a + l.length, 0), data = new ArrayBuffer(32 * n), f = new Float32Array(data), u = new Uint8Array(data);
    let k = 0;
    this.stills = {};
    for (const [what, list] of Object.entries(lists)) {
      list.sort((a, b) => a[0] - b[0]);
      this.stills[what] = { first: k, x: Float32Array.from(list, (q) => q[0]) };
      for (const q of list) { f.set(q.slice(0, 7), 8 * k); u.set([...q[7].map((c) => Math.round(255 * c)), 255], 32 * k + 28); ++k; }
    }
    this.pines = lists.pine;
    if (this.stillBuffer) { g.deleteBuffer(this.stillBuffer); g.deleteVertexArray(this.still); }
    this.stillBuffer = gl.buffer(data); this.still = this.withStill(this.stillBuffer);
    this.rampMeshes();
    this.bunnies = []; this.gifts = [];
    for (let i = 0; i <= end / 10; ++i) for (const j of [0, 1]) if (hill.bunny(i, j, 0)) this.bunnies.push(2 * i + j);
    for (let i = 0; i <= end / 12; ++i) { const q = hill.gift(i); if (q) this.gifts.push([i, q[0], q[1], hill.height(q[0], q[1])]); }
    this.clear();
    while (this.build(0, 1e9));
  }

  write(view, k, x, y, z, nx, ny, shade, u, v) {                    // a vertex of snow; nx, ny: the slopes
    const l = 1 / Math.sqrt(1 + nx * nx + ny * ny), at = k * STRIDE;
    view.setFloat32(at, x, true); view.setFloat32(at + 4, y, true); view.setFloat32(at + 8, z, true);
    view.setInt8(at + 12, Math.round(-127 * nx * l)); view.setInt8(at + 13, Math.round(-127 * ny * l)); view.setInt8(at + 14, Math.round(127 * l)); view.setInt8(at + 15, Math.round(127 * shade));
    view.setUint16(at + 16, clip(Math.round(65535 * u / TILE_UV), 0, 65535), true); view.setUint16(at + 18, clip(Math.round(65535 * v / TILE_UV), 0, 65535), true);
  }

  // makes tiles of snow around x, `budget` rows at most; true while there is more to do
  build(x, budget) {
    const { hill } = this, here = Math.floor(x / LONG);
    if (!this.building) {
      let i = null;
      for (let k = here - BEHIND; k < here - BEHIND + TILES && i === null; ++k) if (k >= -2 && k <= this.last && !this.tiles.some((t) => t.i === k)) i = k;
      if (i === null) return false;
      const t = this.tiles.find((t) => t.i === null || t.i < here - BEHIND || t.i >= here - BEHIND + TILES);
      t.i = null;
      this.building = { t, i, row: 0, z0: hill.surface([i * LONG, hill.course(i * LONG)[0]], 0)[0], near: this.pines.filter((p) => p[0] > i * LONG - 4 && p[0] < i * LONG + LONG + 4) };
    }
    const b = this.building, view = new DataView(this.tileData), end = Math.min(b.row + budget, ROWS + 1), y0 = hill.course(b.i * LONG)[0];
    for (; b.row < end; ++b.row) {
      const px = b.i * LONG + b.row * LONG / ROWS, [yc, d1] = hill.course(px), k = Math.sqrt(1 + d1 * d1), xy = new Float32Array(2 * WIDE);
      for (let c = 0; c < WIDE; ++c) { xy[2 * c] = px; xy[2 * c + 1] = yc + SIDE[c] * k; }
      const h = hill.surface(xy, 0);
      for (let c = 0; c < WIDE; ++c) {
        const y = xy[2 * c + 1], z = h[3 * c], shade = this.pineShade(b.near, px, y, z);
        for (const [row, low] of b.row === 0 ? [[0, 0.12], [1, 0]] : b.row === ROWS ? [[ROWS + 1, 0], [ROWS + 2, 0.12]] : [[b.row + 1, 0]])
          this.write(view, row * WIDE + c, px - b.i * LONG, y - y0, z - b.z0 - low, h[3 * c + 1], h[3 * c + 2], shade, b.row / ROWS * (this.along[b.i + 3] - this.along[b.i + 2] || LONG), SIDE[c] + 11.3);
      }
    }
    if (b.row > ROWS) {
      const g = this.gl.g;
      g.bindBuffer(g.ARRAY_BUFFER, b.t.buffer); g.bufferSubData(g.ARRAY_BUFFER, 0, this.tileData);
      b.t.i = b.i; b.t.at = [b.i * LONG, y0, b.z0];
      this.building = null;
    }
    return true;
  }
  // how much sun gets past the pines
  pineShade(pines, x, y, z) {
    const l = Math.hypot(SUN[0], SUN[1]), ux = -SUN[0] / l, uy = -SUN[1] / l;
    let s = 1;
    for (const p of pines) {
      const dx = x - p[0], dy = y - p[1], high = 1.15 * p[6], a = (dx * ux + dy * uy) * SUN[2] / l - (p[2] - z), c = Math.abs(dx * uy - dy * ux);
      if (a < -0.3 * p[4] || a > high) continue;
      const wide = 0.52 * p[4] * (1 - clip(a / high, 0, 1)), soft = 0.05 + 0.12 * Math.max(a, 0);
      s = Math.min(s, clip((c - wide + soft) / (2 * soft), 0, 1));
    }
    return 0.12 + 0.88 * s;
  }

  rampMeshes() {                                 // on top of the snow, along each ramp, and its lip
    const { gl, hill } = this, { g } = gl, U = 28, w = [];
    for (let k = 0; k < 9; ++k) w.push(-1.15 + 0.0375 * k);
    for (let k = 0; k < 21; ++k) w.push(-0.8 + 0.08 * k);
    for (let k = 0; k < 9; ++k) w.push(0.85 + 0.0375 * k);
    if (!this.rampIndex) {
      const t = [];
      for (let r = 0; r <= U; ++r) if (r !== U - 1) for (let c = 0; c + 1 < w.length; ++c) { const a = r * w.length + c, b = a + w.length; t.push(a, b, b + 1, a, b + 1, a + 1); }
      this.rampIndex = gl.buffer(new Uint16Array(t), false, g.ELEMENT_ARRAY_BUFFER); this.rampCount = t.length;
    }
    for (const r of this.rampList || []) { g.deleteBuffer(r.buffer); g.deleteVertexArray(r.array); }
    this.rampList = this.ramps.map((cell) => {
      const [kx, ky, c, s] = hill.kicker(cell), n = w.length, data = new DataView(new ArrayBuffer((U + 2) * n * STRIDE)), xy = [];
      for (let r = 0; r < U; ++r) for (const q of w) { const u = 1.5995 * r / (U - 1); xy.push(kx + u * c - q * s, ky + u * s + q * c); }
      const z0 = hill.height(kx, ky), top = hill.surface(xy).slice(), bare = hill.surface(xy, 0).slice();
      const near = this.pines.filter((p) => Math.abs(p[0] - kx) < 5);
      for (let k = 0; k < U * n; ++k) this.write(data, k, xy[2 * k] - kx, xy[2 * k + 1] - ky, top[3 * k] + 0.0015 - z0, top[3 * k + 1], top[3 * k + 2], this.pineShade(near, xy[2 * k], xy[2 * k + 1], top[3 * k]), 1.5995 * Math.floor(k / n) / (U - 1), w[k % n] + 11.3);
      for (let k = 0; k < n; ++k) for (const low of [0, 1]) {
        const j = (U - 1) * n + k;
        this.write(data, (U + low) * n + k, xy[2 * j] - kx, xy[2 * j + 1] - ky, (low ? bare[3 * j] - 0.02 : top[3 * j] + 0.0015) - z0, -3 * c, -3 * s, 1, 0.5, w[k] + 11.3);
      }
      const buffer = gl.buffer(data.buffer);
      return { x: kx, at: [kx, ky, z0], buffer, array: gl.array([[buffer, this.snowLayout()]], this.rampIndex) };
    });
  }

  snowTexture(n = 256) {                         // groomed: fine ridges along the hill, a little noise; tiles
    const { g } = this.gl, r = random(1), img = new Uint8Array(4 * n * n), noise = Float32Array.from({ length: n * n }, () => normal(r)), ext = g.getExtension("EXT_texture_filter_anisotropic");
    for (let y = 0; y < n; ++y) for (let x = 0; x < n; ++x) {
      let q = 0; for (const [a, b] of [[0, 0], [1, 0], [0, 1], [1, 1]]) q += noise[(y + b) % n * n + (x + a) % n];
      const v = 0.955 + 0.045 * Math.cos(2 * Math.PI * 16 * y / n) + 0.007 * q;
      for (let c = 0; c < 4; ++c) img[4 * (y * n + x) + c] = c === 3 ? 255 : clip(255 * v, 0, 255);
    }
    this.snowTex = g.createTexture(); g.activeTexture(g.TEXTURE1); g.bindTexture(g.TEXTURE_2D, this.snowTex);
    g.texImage2D(g.TEXTURE_2D, 0, g.RGBA, n, n, 0, g.RGBA, g.UNSIGNED_BYTE, img); g.generateMipmap(g.TEXTURE_2D);
    g.texParameteri(g.TEXTURE_2D, g.TEXTURE_MIN_FILTER, g.LINEAR_MIPMAP_LINEAR);
    if (ext) g.texParameterf(g.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT, 4);
    g.activeTexture(g.TEXTURE0);
  }

  mountains() {                                  // far away, around the camera wherever it is
    const { gl } = this, r = random(8), A = 180, T = 16, ring = (n) => { const v = Array.from({ length: n }, r); return (a) => { const q = a * n, i = Math.floor(q) % n, f = q - Math.floor(q); return v[i] * (1 - f) + v[(i + 1) % n] * f; }; };
    const p1 = ring(17), p2 = ring(41), rough = Array.from({ length: T + 1 }, () => [ring(60), ring(90)]), P = [];
    for (let i = 0; i <= T; ++i) for (let j = 0; j <= A; ++j) {
      const t = i / T, a = j / A, peak = 0.30 + 0.75 * p1(a % 1) + 0.35 * p2(a % 1), q = 9 * rough[i][0](a % 1) + 5 * rough[i][1](a % 1), d = 130 + 200 * t;
      P.push([d * Math.cos(2 * Math.PI * a), d * Math.sin(2 * Math.PI * a), -75 + 62 * t + 34 * t ** 1.6 * peak + (q - 7) * t * (1 - 0.6 * t)]);
    }
    const v = new Float32Array(6 * 6 * A * T), W = A + 1;
    let k = 0;
    for (let i = 0; i < T; ++i) for (let j = 0; j < A; ++j) for (const tri of [[0, W + 1, W], [0, 1, W + 1]]) {      // (flat: rock and ice)
      const [a, b, c] = tri.map((q) => P[i * W + j + q]), e = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], f = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
      let n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]]; const l = Math.hypot(...n) * Math.sign(n[2] || 1); n = n.map((x) => x / l);
      for (const q of [a, b, c]) { v.set([...q, ...n], k); k += 6; }
    }
    this.farArray = gl.array([[gl.buffer(v), [[0, 3, F32, false, 24, 0], [1, 3, F32, false, 24, 12]]]]); this.farCount = k / 6;
  }

  // ---- tracks and powder ------------------------------------------------------------------------------------------------
  clear() {
    this.trackLast = [null, null]; this.trackNext = this.trackMost = 0; this.before = this.chase = null; this.up = 0; this.v = [0, 0, 0];
    this.flakes.fill(0); this.flakeV.fill(9); this.trackDirty = [0, 0];
  }
  puff(at, v, n, spread = 0.35, wide = 0.03) {
    const r = this.random;
    for (let i = 0; i < Math.min(Math.floor(n), FLAKES); ++i) {
      const k = this.flakeNext, s = 0.3 + 0.8 * r();
      this.flakeNext = (k + 1) % FLAKES;
      for (let c = 0; c < 3; ++c) { this.flakes[4 * k + c] = at[c] + wide * normal(r); this.flakeV[4 * k + c] = v[c] * s + spread * normal(r); }
      this.flakes[4 * k + 3] = this.flakeSize[k]; this.flakeV[4 * k + 3] = 0.25 * r();
    }
  }
  // after every simulated step. L: the links, turn: the turn rate it is asked for
  ride(L, turn, phase, dt = 0.02) {
    const { hill } = this, base = [L[0], L[1], L[2]], b = this.before;
    const v = this.v = b && Math.max(...base.map((x, i) => Math.abs(x - b[i]))) < 0.4 ? base.map((x, i) => (x - b[i]) / dt) : [0, 0, 0], speed = Math.hypot(v[0], v[1]);
    this.before = base;
    let up = true;
    [LINKS.indexOf("ski_left"), LINKS.indexOf("ski_right")].forEach((s, i) => {
      const at = [L[7 * s], L[7 * s + 1], L[7 * s + 2]];
      let here = null, over = 1;
      for (const y of [0.0125, -0.0125]) {                             // the ski's lower edge
        const e = rotate(L, 7 * s + 3, [-0.07, y, -0.0015]).map((x, c) => x + at[c]), o = e[2] - hill.height(e[0], e[1]);
        if (o < over) { over = o; here = e; }
      }
      if (!(over < 0.006 && phase === 0)) { this.trackLast[i] = null; return; }
      up = false;
      const last = this.trackLast[i], gone = last ? Math.hypot(here[0] - last[0], here[1] - last[1]) : 9;
      if (gone > 0.075) {
        if (gone < 0.4) {
          const many = Math.ceil(gone / 0.092), dx = (here[0] - last[0]) / gone, dy = (here[1] - last[1]) / gone;
          for (let m = 0; m < many; ++m) this.track(last[0] + (m + 0.5) / many * (here[0] - last[0]), last[1] + (m + 0.5) / many * (here[1] - last[1]), dx, dy);
        }
        this.trackLast[i] = here;
      }
      const push = Math.abs(turn) * speed;                             // powder to the outside of the turn
      if (push > 1.6 && speed > 1) {
        const o = -Math.sign(turn) * 0.75 * push / 5 / speed;
        this.puff(here, [0.45 * v[0] - o * v[1], 0.45 * v[1] + o * v[0], 0.45 * v[2] + 0.55], 1.5 * (push - 1.6) + this.random(), 0.22, 0.02);
      }
    });
    if (up) ++this.up;
    else {
      if (this.up > 12) this.puff([base[0], base[1], base[2] - 0.11], [0.5 * v[0], 0.5 * v[1], 0.8], 130, 0.55, 0.05);       // a landing
      this.up = 0;
    }
    if (phase === 1 && base[2] - hill.height(base[0], base[1]) < 0.12) this.puff([base[0], base[1], base[2] - 0.05], [0.4 * v[0], 0.4 * v[1], 0.4 * v[2] + 0.5], 4 + 9 * Math.min(speed, 4), 0.5, 0.06);
    const f = this.flakes, w = this.flakeV, slow = 1 - 1.6 * dt;
    for (let k = 0; k < 4 * FLAKES; k += 4) if (f[k + 3] > 0) {
      w[k + 2] -= 4.0 * dt;
      for (let c = 0; c < 3; ++c) f[k + c] += dt * (w[k + c] *= slow);
      if ((w[k + 3] += dt) > 0.9) f[k + 3] = 0;
    }
  }
  track(x, y, dx, dy) {
    const h = this.hill.surface([x, y]), l = 1 / Math.sqrt(1 + h[1] * h[1] + h[2] * h[2]), n = [-h[1] * l, -h[2] * l, l], k = this.trackNext, up = 0.0032 + 0.0004 * (k % 3);
    let e = n[0] * dx + n[1] * dy, a = [dx - e * n[0], dy - e * n[1], -e * n[2]];
    e = Math.hypot(...a); a = a.map((q) => q / e);
    const b = [n[1] * a[2] - n[2] * a[1], n[2] * a[0] - n[0] * a[2], n[0] * a[1] - n[1] * a[0]], w = Math.sqrt(Math.max(1e-9, 1 + a[0] + b[1] + n[2])) / 2;
    this.tracks.set([x + up * n[0], y + up * n[1], h[0] + up * n[2], 1, (b[2] - n[1]) / (4 * w), (n[0] - a[2]) / (4 * w), (a[1] - b[0]) / (4 * w), w], 8 * k);
    this.trackNext = (k + 1) % TRACKS; this.trackMost = Math.max(this.trackMost, k + 1);
    const g = this.gl.g; g.bindBuffer(g.ARRAY_BUFFER, this.trackBuffer); g.bufferSubData(g.ARRAY_BUFFER, 32 * k, this.tracks, 8 * k, 8);
  }

  // ---- the camera ---------------------------------------------------------------------------------------------------------
  overSnow(eye, look, least = 0.13) {            // how much higher the eye has to be for a clear view
    let most = 0;
    for (const t of [0.25, 0.35, 0.5, 0.65, 0.8, 0.92, 1.0]) {
      const p = [0, 1, 2].map((c) => look[c] + t * (eye[c] - look[c]));
      most = Math.max(most, (this.hill.height(p[0], p[1]) + 0.05 + least * t * t - p[2]) / t);
    }
    return most;
  }
  // behind the duck, swinging around with the turn, looking into the corner; it banks a little and widens with speed
  follow(L, turn, phase, dt, distance = 1.25, side = 0, height = 0.36) {
    const { hill, v } = this, base = [L[0], L[1], L[2]], speed = Math.hypot(v[0], v[1]), look = [base[0], base[1], base[2] + 0.06];
    const c = this.chase ||= { look, yaw: Math.atan(hill.course(base[0])[1]), bank: 0, fov: 44, lift: 0, rise: 0, side }, k = (s) => 1 - Math.exp(-dt / s);
    c.look = look.some((x, i) => Math.abs(x - c.look[i]) >= 2) ? look : look.map((x, i) => c.look[i] + k(0.045) * (x - c.look[i]));
    if (speed > 0.5 && phase === 0) {
      const course = Math.atan2(v[1], v[0]), ahead = Math.atan(hill.course(base[0] + 2.2)[1]);
      c.yaw += k(0.24) * wrap(course + 0.4 * wrap(ahead - course) - c.yaw);
    }
    c.bank += k(0.25) * (0.16 * clip(turn * speed / 5, -1.3, 1.3) - c.bank);
    c.fov += k(0.5) * (40 + 3.2 * clip(speed, 0, 6) - c.fov);
    c.side += k(0.2) * wrap(side - c.side);
    const a = c.yaw + c.side, f = [Math.cos(a), Math.sin(a), 0], eye = [c.look[0] - distance * f[0], c.look[1] - distance * f[1], c.look[2] + height];
    const now = hill.height(eye[0], eye[1]) + 0.07 - eye[2], ground = hill.height(base[0], base[1]);
    let soon = 0;
    for (const s of [0, 0.15, 0.3, 0.45]) {
      const m = [v[0] * s, v[1] * s, 0]; m[2] = hill.height(base[0] + m[0], base[1] + m[1]) - ground;
      soon = Math.max(soon, this.overSnow(eye.map((x, i) => x + m[i]), c.look.map((x, i) => x + m[i])));
    }
    const w = soon > c.lift ? 9 : 4;                                   // (a spring: no jolt where a ramp ends)
    c.rise += dt * (w * w * (soon - c.lift) - 2 * w * c.rise);
    c.lift += dt * c.rise;
    if (c.lift < now) { c.lift = now; c.rise = Math.max(c.rise, 0); }
    eye[2] += c.lift;
    return { eye, into: [c.look[0] + 0.30 * f[0], c.look[1] + 0.30 * f[1], c.look[2] + 0.05], up: [-c.bank * f[1], c.bank * f[0], 1], fov: c.fov, look: c.look };
  }

  // ---- a picture ------------------------------------------------------------------------------------------------------------
  // of: {links, cam: from follow(), time, pack, ball, storm: 0..1, cheer: seconds since the finish or null, page: retro.js}
  draw({ links, cam, time, pack, ball, storm = 0, cheer = null, page = null, scale = 1 }) {
    const { gl, info } = this, { g } = gl, aspect = gl.canvas.width / gl.canvas.height, mix = (a, b) => a.map((x, i) => x + storm * (b[i] - x)), x = cam.look[0];
    const half = Math.tan(cam.fov * Math.PI / 360), tall = Math.max(half, 0.40 * half / 0.42 / aspect);                    // (upright: wide enough to see the next gate)
    gl.camera(cam.eye, cam.into, cam.up, tall, cam.look, [...mix([0.80, 0.89, 0.98], [0.80, 0.84, 0.89]), 1 / (95 - 40 * storm)], mix([0.38, 0.62, 0.92], [0.66, 0.73, 0.82]));
    for (let k = 0; k < 18; ++k) { this.p.set(links.subarray(7 * k, 7 * k + 3), 3 * k); this.q.set(links.subarray(7 * k + 3, 7 * k + 7), 4 * k); }
    const living = this.creatures(x, time, pack, ball);
    const duck = (name, cast) => {
      const u = gl.use("duck"), m = info[name];
      g.uniform4fv(u.uQ, this.q); g.uniform3fv(u.uP, this.p); g.uniform1f(u.uCast, cast);
      g.bindVertexArray(this.duck); g.drawElements(g.TRIANGLES, m.count, g.UNSIGNED_INT, 4 * m.first);
    };
    const things = (cast) => {
      g.uniform1f(gl.use("thing").uCast, cast);
      for (const what of cast ? ["stone", "box"] : ["pine", "stone", "box"]) {
        const s = this.stills[what], a = find(s.x, x - (cast ? 3 : 7)), b = find(s.x, x + (cast ? 3 : 105)), m = info[what];
        if (b <= a) continue;
        g.bindVertexArray(this.still); g.bindBuffer(g.ARRAY_BUFFER, this.stillBuffer);
        this.instances(32 * (s.first + a)); g.drawElementsInstanced(g.TRIANGLES, m.count, g.UNSIGNED_INT, 4 * m.first, b - a);
      }
      g.bindVertexArray(this.living); g.bindBuffer(g.ARRAY_BUFFER, this.alive);
      for (const [what, first, n] of living) if (n) { const m = info[what]; this.instances(32 * first); g.drawElementsInstanced(g.TRIANGLES, m.count, g.UNSIGNED_INT, 4 * m.first, n); }
    };
    g.disable(g.BLEND);
    gl.shadows(() => { duck("duck_shadow", 1); things(1); });
    gl.begin();
    duck("duck", 0);
    things(0);
    const u = gl.use("snow"), here = Math.floor(x / LONG);
    g.activeTexture(g.TEXTURE1); g.bindTexture(g.TEXTURE_2D, this.snowTex); g.activeTexture(g.TEXTURE0);
    for (const t of this.tiles) if (t.i !== null) {
      const far = Math.max(t.i * LONG - x, x - (t.i + 1) * LONG), [first, count] = this.level[far < 6 ? 0 : far < 28 ? 1 : 2];
      g.uniform3fv(u.uTile, t.at); g.uniform1f(u.uAlong, this.along[t.i + 2] / 1.2 % 1);
      g.bindVertexArray(t.array); g.drawElements(g.TRIANGLES, count, g.UNSIGNED_SHORT, 2 * first);
    }
    for (const r of this.rampList) if (r.x > x - 6 && r.x < x + 100) {
      g.uniform3fv(u.uTile, r.at); g.uniform1f(u.uAlong, 0);
      g.bindVertexArray(r.array); g.drawElements(g.TRIANGLES, this.rampCount, g.UNSIGNED_SHORT, 0);
    }
    if (this.trackMost) { gl.use("track"); g.bindVertexArray(this.trackArray); g.drawArraysInstanced(g.TRIANGLE_STRIP, 0, 4, this.trackMost); }
    g.depthMask(false);
    g.uniform3fv(gl.use("sky").uTop, gl.frame.top); g.bindVertexArray(gl.empty); g.drawArrays(g.TRIANGLES, 0, 3);
    gl.use("far"); g.bindVertexArray(this.farArray); g.drawArrays(g.TRIANGLES, 0, this.farCount);
    g.enable(g.BLEND); g.blendFunc(g.SRC_ALPHA, g.ONE_MINUS_SRC_ALPHA);
    gl.use("flake"); g.bindBuffer(g.ARRAY_BUFFER, this.flakeBuffer); g.bufferSubData(g.ARRAY_BUFFER, 0, this.flakes);
    g.bindVertexArray(this.flakeArray); g.drawArrays(g.POINTS, 0, FLAKES);
    g.uniform4f(gl.use("fall").uWind, 0.5 * storm, -2.2 * storm, -0.8 * storm, time); g.bindVertexArray(this.fallArray); g.drawArrays(g.POINTS, 0, Math.floor((0.5 + 0.5 * storm) * FALLING));
    if (cheer !== null && cheer < 12) {
      const e = this.hill.length + 5.5,                               // (the duck skis into it)
        y = this.hill.course(e)[0];
      g.uniform4f(gl.use("paper").uFrom, e, y, this.hill.height(e, y) + 0.2, cheer); g.bindVertexArray(this.paperArray); g.drawArrays(g.POINTS, 0, PAPERS);
    }
    if (page && page.n) {
      g.disable(g.DEPTH_TEST);
      g.uniform2f(gl.use("flat").uSize, page.wide, page.high);
      g.bindBuffer(g.ARRAY_BUFFER, this.rectBuffer); g.bufferSubData(g.ARRAY_BUFFER, 0, page.bytes, 0, 20 * page.n);
      g.bindVertexArray(this.rectArray); g.drawArraysInstanced(g.TRIANGLE_STRIP, 0, 4, page.n);
      g.enable(g.DEPTH_TEST);
    }
    g.depthMask(true); g.disable(g.BLEND); g.bindVertexArray(null);
  }
  instances(offset) {
    const { gl } = this;
    gl.attribute(3, 4, F32, false, 32, offset, 1); gl.attribute(4, 3, F32, false, 32, offset + 16, 1); gl.attribute(5, 4, U8, true, 32, offset + 28, 1);
  }
  creatures(x, time, pack, ball) {               // [[mesh, first instance, how many]]
    const f = new Float32Array(this.livingData), u = new Uint8Array(this.livingData), { hill } = this, out = [];
    let n = 0, first = 0;
    const put = (a, b, z, yaw) => { if (n < 64) { f.set([a, b, z, yaw, 1, 1, 1], 8 * n); u.fill(255, 32 * n + 28, 32 * n + 32); ++n; } }, done = (what) => { out.push([what, first, n - first]); first = n; };
    for (const k of this.bunnies) {
      const cell = 10 * (k >> 1) + 5 - x;
      if (cell < -9 || cell > 60 || pack[3 + (k >> 5)] >>> (k & 31) & 1) continue;
      const b = hill.bunny(k >> 1, k & 1, time);
      if (b) put(b[0], b[1], hill.height(b[0], b[1]) + b[2], Math.atan(hill.course(b[0])[1]) + b[3] * Math.PI / 2);
    }
    done("bunny");
    for (const [i, gx, gy, gz] of this.gifts) if (i > pack[2] && gx - x > -5 && gx - x < 60) put(gx, gy, gz + 0.03 + 0.02 * Math.sin(3 * time + i), 1.2 * time + i);
    done("gift");
    if (ball) put(...ball, 0);
    done("ball");
    const g = this.gl.g; g.bindBuffer(g.ARRAY_BUFFER, this.alive); if (n) g.bufferSubData(g.ARRAY_BUFFER, 0, u, 0, 32 * n);
    return out;
  }
}
const find = (xs, x) => { let a = 0, b = xs.length; while (a < b) { const m = a + b >> 1; if (xs[m] < x) a = m + 1; else b = m; } return a; };

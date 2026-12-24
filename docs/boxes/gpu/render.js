// Draws the boxes with WebGPU straight from the simulation's buffer of bodies (nothing is read back): cartons painted in
// the shader as bullet4_boxstack.cpp paints their textures, the pallets' boards, a marble floor, the sun with a shadow
// map, 4 samples a pixel.
import { BOXES, DECK } from './scene_pallets.js';

const FOV = 58 * Math.PI / 180;   // vertical
const SUN = [2, -6, 5];
export const HORIZON = [0.70, 0.75, 0.83];

const sub = (a, b) => a.map((x, k) => x - b[k]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(...a); return a.map((x) => x / l); };
const linear = (c) => [16, 8, 0].map((s) => (((c >> s) & 255) / 255) ** 2.2);
// column-major 4 x 4
const mul = (a, b) => { const m = new Array(16).fill(0); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) m[4 * c + r] += a[4 * k + r] * b[4 * c + k]; return m; };
const viewMatrix = (eye, right, up, back) => [right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0, -dot(right, eye), -dot(up, eye), -dot(back, eye), 1];

// The camera: a point looked at, from a distance, at a heading and a height (degrees, as the example's setCamera).
export class Camera {
  constructor() { this.set([0, 0, 0.5], 2, -40, -11); }
  set(target, distance, yaw, pitch) { Object.assign(this, { target: [...target], distance, yaw, pitch }); }
  axes() {
    const y = this.yaw * Math.PI / 180, p = this.pitch * Math.PI / 180;
    const forward = [-Math.sin(y) * Math.cos(p), Math.cos(y) * Math.cos(p), Math.sin(p)];
    const right = unit(cross(forward, [0, 0, 1]));
    return { forward, right, up: cross(right, forward), eye: this.target.map((t, k) => t - this.distance * forward[k]) };
  }
  // The ray through a point of the canvas (0 to 1 from its upper left corner).
  ray(u, v, aspect) {
    const { forward, right, up, eye } = this.axes(), h = Math.tan(FOV / 2), x = (2 * u - 1) * h * aspect, y = (1 - 2 * v) * h;
    return { from: eye, dir: unit(forward.map((f, k) => f + x * right[k] + y * up[k])) };
  }
  matrix(aspect) {
    const { forward, right, up, eye } = this.axes(), f = 1 / Math.tan(FOV / 2), near = Math.min(0.05, 0.1 * this.distance);
    // (depth reversed, the far plane at infinity)
    const projection = [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, 0, -1, 0, 0, near, 0];
    return { matrix: mul(projection, viewMatrix(eye, right, up, forward.map((x) => -x))), eye };
  }
}

const WGSL = /* wgsl */`
struct Frame {
  camera: mat4x4<f32>, sunView: mat4x4<f32>,
  eye: vec4<f32>, sun: vec4<f32>,
  grip: vec4<f32>,      // the dragged box: where it is held in its frame; w: its body (0: none)
  pull: vec4<f32>,      // and the point it is pulled to; w: the shadow map's texel [m]
  grid: vec4<f32>,      // the pallets a side, their pitch in x and y; w: the floor's half size
  view: vec4<f32>,      // the canvas [pixels]
}
struct Body { pos: vec4<f32>, quat: vec4<f32>, linVel: vec4<f32>, angVel: vec4<f32>, more: vec4<f32> }
struct Board { centre: vec4<f32>, half: vec4<f32>, color: vec4<f32> }
struct Paint { half: vec4<f32>, board: vec4<f32>, strap: vec4<f32> }
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> shown: array<u32>;     // the boxes drawn: their bodies
@group(0) @binding(3) var<storage, read> boards: array<Board>;
@group(0) @binding(4) var<uniform> paints: array<Paint, 19>;
@group(1) @binding(0) var shadowMap: texture_depth_2d;
@group(1) @binding(1) var shadowSampler: sampler_comparison;

const HORIZON = vec3<f32>(${HORIZON.join(', ')});

fn turn(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }

// vertex i of a box's 36: its corner (-1 or 1 each) and its face's normal
struct Corner { at: vec3<f32>, normal: vec3<f32> }
fn corner(i: u32) -> Corner {
  let face = i / 6u;
  let axis = face / 2u;
  let side = f32(face % 2u) * 2.0 - 1.0;
  var quad = array<vec2<f32>, 6>(vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
  var p = quad[i % 6u];
  p.x *= side;   // (counter-clockwise from outside)
  var c: Corner;
  if (axis == 0u) { c.at = vec3(side, p.x, p.y); c.normal = vec3(side, 0.0, 0.0); }
  else if (axis == 1u) { c.at = vec3(-p.x, side, p.y); c.normal = vec3(0.0, side, 0.0); }
  else { c.at = vec3(p.x, p.y, side); c.normal = vec3(0.0, 0.0, side); }
  return c;
}

struct Seen {
  @builtin(position) clip: vec4<f32>,
  @location(0) world: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) local: vec3<f32>,
  @location(3) @interpolate(flat) face: vec3<f32>,
  @location(4) @interpolate(flat) which: u32,
}

@vertex fn boxVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> Seen {
  let id = shown[n];
  let k = (id - 1u) % 20u - 1u;
  let c = corner(i);
  var s: Seen;
  s.local = c.at * paints[k].half.xyz;
  s.world = bodies[id].pos.xyz + turn(bodies[id].quat, s.local);
  s.normal = turn(bodies[id].quat, c.normal);
  s.face = c.normal;
  s.which = k;
  s.clip = F.camera * vec4(s.world, 1.0);
  return s;
}
@vertex fn boxShadow(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> @builtin(position) vec4<f32> {
  let id = shown[n];
  return F.sunView * vec4(bodies[id].pos.xyz + turn(bodies[id].quat, corner(i).at * paints[(id - 1u) % 20u - 1u].half.xyz), 1.0);
}
@vertex fn boardVertex(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> Seen {
  let c = corner(i);
  var s: Seen;
  s.local = c.at * boards[n].half.xyz;
  s.world = boards[n].centre.xyz + s.local;
  s.normal = c.normal;
  s.face = c.normal;
  s.which = n;
  s.clip = F.camera * vec4(s.world, 1.0);
  return s;
}
@vertex fn boardShadow(@builtin(vertex_index) i: u32, @builtin(instance_index) n: u32) -> @builtin(position) vec4<f32> {
  return F.sunView * vec4(boards[n].centre.xyz + corner(i).at * boards[n].half.xyz, 1.0);
}

fn hash(p: vec2<f32>) -> f32 {
  var q = fract(vec3(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
fn noise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}
// 1 between a and b, its edges as soft as a pixel
fn band(x: f32, a: f32, b: f32, pixel: f32) -> f32 { return clamp((x - a) / pixel + 0.5, 0.0, 1.0) * clamp((b - x) / pixel + 0.5, 0.0, 1.0); }

fn sunlight(world: vec3<f32>, normal: vec3<f32>) -> f32 {
  let facing = dot(normal, F.sun.xyz);
  if (facing <= 0.0) { return 0.0; }
  let p = F.sunView * vec4(world + normal * F.pull.w * 1.5, 1.0);
  let uv = vec2(0.5 + 0.5 * p.x, 0.5 - 0.5 * p.y);
  let texel = 1.0 / f32(textureDimensions(shadowMap).x);
  var lit = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      lit += textureSampleCompareLevel(shadowMap, shadowSampler, uv + 1.2 * texel * vec2(f32(x), f32(y)), p.z - 0.0004);
    }
  }
  if (any(uv < vec2(0.0)) || any(uv > vec2(1.0)) || p.z > 1.0 || p.z < 0.0) { return facing; }   // (outside the map)
  return facing * lit / 9.0;
}
fn light(color: vec3<f32>, world: vec3<f32>, normal: vec3<f32>, open: f32, gloss: f32) -> vec3<f32> {
  let sun = sunlight(world, normal);
  let sky = mix(vec3(0.33, 0.31, 0.30), vec3(0.62, 0.70, 0.86), 0.5 + 0.5 * normal.z) * 0.78 * open;
  let toEye = normalize(F.eye.xyz - world);
  let shine = pow(max(dot(normal, normalize(toEye + F.sun.xyz)), 0.0), 60.0) * gloss * step(0.001, sun);
  return color * (sky + sun * vec3(2.25, 2.10, 1.85)) + shine * vec3(1.0, 0.95, 0.85);
}
fn finish(color: vec3<f32>) -> vec4<f32> {
  let c = max(color, vec3(0.0)) * 0.82;
  let mapped = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);   // (ACES, fitted)
  return vec4(pow(clamp(mapped, vec3(0.0), vec3(1.0)), vec3(1.0 / 2.2)), 1.0);
}

// A carton's face as bullet4_boxstack.cpp's cartonShape paints it: board with fibres and flutes, a strap, tape, a label.
@fragment fn boxFragment(s: Seen) -> @location(0) vec4<f32> {
  let paint = paints[s.which];
  let mm = 1000.0 * s.local;
  let size = 2000.0 * paint.half.xyz;
  let f = select(select(2, 1, abs(s.face.y) > 0.5), 0, abs(s.face.x) > 0.5);
  var at: vec2<f32>;      // [mm] from the face's upper left corner
  var face: vec2<f32>;    // its size
  if (f == 0) { at = vec2(mm.y, -mm.z); face = size.yz; }
  else if (f == 1) { at = vec2(mm.x, -mm.z); face = size.xz; }
  else { at = vec2(mm.x, -mm.y); face = size.xy; }
  at += 0.5 * face;
  let pixel = max(max(fwidth(at.x), fwidth(at.y)), 0.02);
  let fine = clamp(1.5 / pixel - 0.3, 0.0, 1.0);   // (details finer than a pixel fade out)
  var c = paint.board.rgb;
  if (f > 0) {
    let tape = 0.60 * size.x;
    let strap = 0.80 * size.x;
    var taped = band(at.x, tape, tape + 32.0, pixel);
    if (f == 1) { taped *= band(at.y, -9.0, 27.0, pixel); }
    c = mix(c, vec3(0.644, 0.497, 0.248), taped);
    c = mix(c, paint.strap.rgb, band(at.x, strap, strap + 13.0, pixel));
  }
  var label = 0.0;
  if (f < 2 && size.z > 150.0) {
    let l = at - vec2(28.0, 0.32 * size.z);
    label = band(l.x, 0.0, 86.0, pixel) * band(l.y, 0.0, 58.0, pixel);
    let bar = f32(((u32(max(l.x, 0.0) * 0.9) * 2654435761u + s.which * 97u) >> 13u) & 1u);
    let bars = band(l.x, 8.0, 78.0, pixel) * band(l.y, 28.0, 50.0, pixel) * mix(0.5, bar, fine);
    let line = step(fract(l.y / 5.0), 0.4);
    let lines = band(l.x, 8.0, 60.0, pixel) * band(l.y, 7.0, 22.0, pixel) * mix(0.4, line, fine);
    c = mix(c, mix(vec3(0.88, 0.86, 0.80), vec3(0.024, 0.028, 0.034), max(bars, lines)), label);
  }
  let edge = min(min(at.x, face.x - at.x), min(at.y, face.y - at.y));
  var shade = 1.0 + fine * (0.05 * (hash(floor(at * 2.0)) - 0.5) + 0.05 * sin(at.x * 1.1)) + 0.07 * (noise(at * 0.03 + f32(s.which) * 7.0) - 0.5);
  shade *= 1.0 - 0.45 * exp(-edge / max(1.6, 0.6 * pixel)) * min(1.0, 3.0 / pixel);
  return finish(light(c * shade, s.world, normalize(s.normal), 1.0, 0.03 + 0.05 * label));
}

@fragment fn boardFragment(s: Seen) -> @location(0) vec4<f32> {
  let b = boards[s.which];
  let along = select(s.local.y, s.local.x, b.half.x > b.half.y);
  let over = select(s.local.x, s.local.y, b.half.x > b.half.y) + s.local.z;
  let seed = f32(s.which % 22u) * 3.7;
  let pixel = max(fwidth(over), 1e-5);
  let grain = noise(vec2(along * 9.0 + seed, over * 240.0 + seed)) * clamp(0.004 / pixel, 0.0, 1.0);
  let c = b.color.rgb * (0.80 + 0.32 * grain + 0.16 * noise(vec2(along * 5.0, over * 30.0) + seed));
  return finish(light(c, s.world, s.normal, 0.45 + 0.55 * smoothstep(0.0, 0.16, s.world.z), 0.0));
}

struct Ground { @builtin(position) clip: vec4<f32>, @location(0) at: vec2<f32> }
@vertex fn floorVertex(@builtin(vertex_index) i: u32) -> Ground {
  var quad = array<vec2<f32>, 6>(vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
  var g: Ground;
  g.at = quad[i] * F.grid.w;
  g.clip = F.camera * vec4(g.at, 0.0, 1.0);
  return g;
}
@fragment fn floorFragment(g: Ground) -> @location(0) vec4<f32> {
  let pixel = max(fwidth(g.at.x), fwidth(g.at.y));
  // marble squares of 0.5 m, two tones, with veins
  let square = g.at * 2.0;
  let soft = max(2.0 * pixel, 1e-4);
  let e = (abs(fract(square * 0.5) - 0.5) - 0.25) * 2.0;    // (in squares, from the nearest line)
  let sx = clamp(e / soft, vec2(-0.5), vec2(0.5)) * 2.0;
  let check = 0.5 + 0.5 * sx.x * sx.y;
  let near = clamp(0.02 / pixel - 0.1, 0.0, 1.0);
  let w = g.at + 0.35 * vec2(noise(g.at * 2.3), noise(g.at * 2.1 + 9.0));
  let cloud = noise(w * 1.7) * 0.6 + noise(w * 4.1) * 0.3 + noise(w * 9.0) * 0.1;
  let vein = exp(-28.0 * abs(noise(w * 1.3 + 4.0) - 0.5)) * 0.35 * near;
  var c = mix(vec3(0.42, 0.55, 0.76), vec3(0.70, 0.78, 0.85), mix(0.5, check, clamp(0.35 / soft, 0.0, 1.0)));
  c *= 0.92 + 0.16 * (cloud - 0.5) * near;
  c = mix(c, vec3(0.30, 0.44, 0.68), vein);
  // darker near a pallet's foot
  let side = F.grid.x;
  let cell = clamp(round(g.at / F.grid.yz + 0.5 * (side - 1.0)), vec2(0.0), vec2(side - 1.0)) - 0.5 * (side - 1.0);
  let away = length(max(abs(g.at - cell * F.grid.yz) - vec2(${DECK[0]}, ${DECK[1]}), vec2(0.0)));
  let open = 1.0 - 0.55 * exp(-away / 0.10);
  let world = vec3(g.at, 0.0);
  let lit = light(c * 0.80, world, vec3(0.0, 0.0, 1.0), open, 0.0);
  let far = length(world - F.eye.xyz);
  let toEye = normalize(F.eye.xyz - world);
  let mirror = 0.04 + 0.5 * pow(1.0 - max(toEye.z, 0.0), 5.0);
  let haze = 1.0 - exp(-pow(far / (9.0 + 2.4 * side), 2.0));
  return finish(mix(mix(lit, HORIZON * 1.25, mirror), skyAt(1.0 - 2.0 * g.clip.y / F.view.y), haze));   // (fades into the sky behind it)
}

fn skyAt(y: f32) -> vec3<f32> { return mix(HORIZON * 1.15, vec3(0.50, 0.60, 0.78) * 1.05, smoothstep(0.0, 1.2, y)); }
struct Sky { @builtin(position) clip: vec4<f32>, @location(0) y: f32 }
@vertex fn skyVertex(@builtin(vertex_index) i: u32) -> Sky {
  let p = vec2(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  return Sky(vec4(p, 0.0, 1.0), p.y);
}
@fragment fn skyFragment(s: Sky) -> @location(0) vec4<f32> {
  return finish(skyAt(s.y));
}

// the pull on the dragged box: a line from where it is held
@vertex fn pullVertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  let id = u32(F.grip.w);
  let a = F.camera * vec4(bodies[id].pos.xyz + turn(bodies[id].quat, F.grip.xyz), 1.0);
  let b = F.camera * vec4(F.pull.xyz, 1.0);
  let along = normalize((b.xy / b.w - a.xy / a.w) * F.view.xy + vec2(1e-4, 0.0));
  var ends = array<vec2<f32>, 6>(vec2(0.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0), vec2(0.0, -1.0), vec2(1.0, 1.0), vec2(0.0, 1.0));
  let e = ends[i];
  let p = select(a, b, e.x > 0.5);
  let off = vec2(-along.y, along.x) * e.y * F.view.z / F.view.xy;
  return vec4(p.xy + off * p.w, p.w, p.w);   // (in front of everything)
}
@fragment fn pullFragment() -> @location(0) vec4<f32> { return vec4(1.0, 0.33, 0.12, 1.0); }
`;

export class Renderer {
  static async create(device, canvas, { shadowSize = 2048 } = {}) {
    const r = new Renderer();
    r.device = device;
    r.canvas = canvas;
    r.context = canvas.getContext('webgpu');
    r.format = navigator.gpu.getPreferredCanvasFormat();
    r.context.configure({ device, format: r.format, alphaMode: 'opaque' });
    r.shadowSize = shadowSize;
    const module = device.createShaderModule({ code: WGSL, label: 'render' });
    const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
    if (errors.length) throw new Error('render: ' + errors.map((m) => `${m.message} (line ${m.lineNum}: ${WGSL.split('\n')[m.lineNum - 1]})`).join('\n'));
    const both = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    r.layout0 = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: both, buffer: { type: 'uniform' } }, { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } }, { binding: 3, visibility: both, buffer: { type: 'read-only-storage' } },
      { binding: 4, visibility: both, buffer: { type: 'uniform' } }] });
    const layout1 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'comparison' } }] });
    const full = device.createPipelineLayout({ bindGroupLayouts: [r.layout0, layout1] }), depthOnly = device.createPipelineLayout({ bindGroupLayouts: [r.layout0] });
    const draw = (name, compare = 'greater', write = true, cullMode = 'back') => device.createRenderPipelineAsync({ label: name, layout: full,
      vertex: { module, entryPoint: `${name}Vertex` }, fragment: { module, entryPoint: `${name}Fragment`, targets: [{ format: r.format }] },
      primitive: { topology: 'triangle-list', cullMode }, depthStencil: { format: 'depth32float', depthCompare: compare, depthWriteEnabled: write }, multisample: { count: 4 } });
    const shadow = (name) => device.createRenderPipelineAsync({ label: `${name} shadow`, layout: depthOnly, vertex: { module, entryPoint: `${name}Shadow` },
      primitive: { topology: 'triangle-list', cullMode: 'back' }, depthStencil: { format: 'depth32float', depthCompare: 'less', depthWriteEnabled: true, depthBias: 2, depthBiasSlopeScale: 2 } });
    [r.box, r.board, r.floor, r.sky, r.pull, r.boxShadow, r.boardShadow] = await Promise.all([draw('box'), draw('board'), draw('floor', 'greater', true, 'none'),
      draw('sky', 'always', false, 'none'), draw('pull', 'always', false, 'none'), shadow('box'), shadow('board')]);
    r.shadowMap = device.createTexture({ size: [shadowSize, shadowSize], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    r.group1 = device.createBindGroup({ layout: layout1, entries: [{ binding: 0, resource: r.shadowMap.createView() },
      { binding: 1, resource: device.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' }) }] });
    r.frame = device.createBuffer({ size: 224, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    r.paints = device.createBuffer({ size: 19 * 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(r.paints, 0, new Float32Array(BOXES.flatMap((b) => [...b.half, 0, ...linear(b.color), 0, ...linear(b.strap), 0])));
    return r;
  }

  // The scene drawn: its bodies' buffer, the pallets' boards.
  setScene(scene, bodies) {
    const { device } = this, boards = [], pine = [0.80, 0.62, 0.40], dark = [0.66, 0.49, 0.30];
    for (let p = 0; p < scene.pallets; p++) {
      const [px, py] = scene.spot(p);
      const board = (x, y, z, w, d, h, c) => boards.push(x / 1000 + px, y / 1000 + py, z / 1000, 0, w / 2000, d / 2000, h / 2000, 0, ...c.map((v) => v ** 2.2), 0);
      for (let i = 0; i < 7; i++) board(-350 + i * 116.6, 0, 133, 98, 600, 22, i % 2 ? pine : dark);
      for (const j of [-1, 0, 1]) {
        board(0, j * 250, 111, 800, 100, 22, dark);
        board(0, j * 250, 11, 800, 100, 22, pine);
        for (const i of [-1, 0, 1]) board(i * 328, j * 250, 61, 144, 100, 78, dark);
      }
    }
    this.shown?.destroy(); this.boards?.destroy();
    this.scene = scene;
    this.numBoards = boards.length / 12;
    this.boards = device.createBuffer({ size: boards.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.boards, 0, new Float32Array(boards));
    this.shown = device.createBuffer({ size: scene.boxes * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.numShown = 0;
    this.group0 = device.createBindGroup({ layout: this.layout0, entries: [this.frame, bodies, this.shown, this.boards, this.paints].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    // the sun over the camera's shoulder: its map covers the pallets
    const width = Math.max(1.5, 0.62 * Math.hypot(scene.side * 1.6, scene.side * 1.4) + 0.6), back = unit(SUN), centre = [0, 0, 0.4], deep = width + 2;
    const right = unit(cross([0, 0, 1], back)), up = cross(back, right), eye = centre.map((c, k) => c + deep * back[k]);
    const ortho = [1 / width, 0, 0, 0, 0, 1 / width, 0, 0, 0, 0, -1 / (2 * deep), 0, 0, 0, 0, 1];
    this.sunView = mul(ortho, viewMatrix(eye, right, up, back));
    this.texel = 2 * width / this.shadowSize;
    this.sun = back;
  }
  show(bodies) {
    this.numShown = bodies.length;
    if (bodies.length) this.device.queue.writeBuffer(this.shown, 0, new Uint32Array(bodies));
  }

  resize(width, height) {
    if (this.canvas.width === width && this.canvas.height === height && this.color) return;
    this.canvas.width = width; this.canvas.height = height;
    this.color?.destroy(); this.depth?.destroy();
    const target = (format) => this.device.createTexture({ size: [width, height], sampleCount: 4, format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.color = target(this.format); this.depth = target('depth32float');
  }

  draw(encoder, camera, pull = null, pixelRatio = 1) {
    const { width, height } = this.canvas, { matrix, eye } = camera.matrix(width / height), s = this.scene;
    this.device.queue.writeBuffer(this.frame, 0, new Float32Array([...matrix, ...this.sunView, ...eye, 0, ...this.sun, 0,
      ...(pull ? [...pull.grip, pull.body, ...pull.target] : [0, 0, 0, 0, 0, 0, 0]), this.texel, s.side, 1.6, 1.4, 60 + 4 * s.side, width, height, 1.6 * pixelRatio, 0]));
    const shadow = encoder.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: this.shadowMap.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } });
    shadow.setBindGroup(0, this.group0);
    shadow.setPipeline(this.boardShadow); shadow.draw(36, this.numBoards);
    if (this.numShown) { shadow.setPipeline(this.boxShadow); shadow.draw(36, this.numShown); }
    shadow.end();
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: this.color.createView(), resolveTarget: this.context.getCurrentTexture().createView(), clearValue: [0.7, 0.75, 0.83, 1], loadOp: 'clear', storeOp: 'discard' }],
      depthStencilAttachment: { view: this.depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' } });
    pass.setBindGroup(0, this.group0); pass.setBindGroup(1, this.group1);
    pass.setPipeline(this.sky); pass.draw(3);
    if (this.numShown) { pass.setPipeline(this.box); pass.draw(36, this.numShown); }
    pass.setPipeline(this.board); pass.draw(36, this.numBoards);
    pass.setPipeline(this.floor); pass.draw(6);
    if (pull) { pass.setPipeline(this.pull); pass.draw(6); }
    pass.end();
  }
}

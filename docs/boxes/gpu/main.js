// The page: pallets of boxes simulated by Bullet 4's kernels on WebGPU (engine.js), drawn by render.js.
import { createDevice, KernelLibrary } from './gpu.js';
import { KERNELS } from './kernels.js';
import { Bullet4Gpu } from './engine.js';
import { buildPallets, bodyOf, BOXES, IMPACT_STEP } from './scene_pallets.js';
import { Camera, Renderer } from './render.js';

const el = (id) => document.getElementById(id), canvas = el('canvas'), query = new URLSearchParams(location.search);
const small = matchMedia('(pointer: coarse)').matches || Math.min(innerWidth, innerHeight) < 560;
const KINDS = {   // (as bullet4_boxstack.cpp's: the discrete ones are the engine's defaults)
  dat: {}, speculative: { dat: false },
  discrete: { dat: false, speculative: 0, restOffset: 0, substeps: 4, contactHertz: 30 },
};
let kind = KINDS[query.get('contacts')] ? query.get('contacts') : 'dat', impact = !query.has('stack');
let side = [1, 4, 8, 20].includes(+query.get('pallets')) ? +query.get('pallets') : 1;

const camera = new Camera();
let device, lib, renderer, engine = null, scene = null;
let steps = 0, pending = 0, last = 0, slow = false;   // (the simulation's clock, in steps of 1/240 s)
let out = [], touched = false, looked = 0, looking = false;
let ruler = null, reading = false, run = 0;
const pace = { ms: 1.5, inFlight: 0, doneAt: 0, speed: 1 };

function fail(why) {
  el('load').hidden = false;
  el('load').innerHTML = `${why}<br><a href="../">Open the version that runs on the processor</a>`;
  el('top').hidden = el('bottom').hidden = true;
}

async function start() {
  const mine = ++run;
  const next = buildPallets(side, impact);
  const made = await Bullet4Gpu.create(device, next, KINDS[kind], lib);
  if (mine !== run) { made.destroy(); return; }   // (another choice since)
  letGo();
  const old = engine;
  engine = made; scene = next;
  if (old) device.queue.onSubmittedWorkDone().then(() => old.destroy());
  steps = impact ? IMPACT_STEP : 0;
  pending = 0; touched = false; ruler = null; slow = impact;
  out = new Array(scene.pallets).fill(impact ? BOXES.findIndex((b) => !b.out) : 0);
  renderer.setScene(scene, engine.buffers.bodies);
  show();
  look();
}

function look() {
  const narrow = Math.max(1, 1.15 * innerHeight / Math.max(200, innerWidth));
  if (side > 1) camera.set([0, -0.1 * side, 0.4], (1.1 + 0.80 * side) * narrow, -35, -24);
  else if (impact) camera.set([-0.20, -0.17, 0.87], 0.66 * Math.max(1, 1.25 * narrow), -40, -13);
  else camera.set([0, 0, 0.55], 1.75 * narrow, -35, -14);
}

// The boxes drawn: those released, and each pallet's next one, held above its place.
function show() {
  const list = [];
  for (let p = 0; p < scene.pallets; p++) for (let k = 0; k < BOXES.length && k <= out[p]; k++) list.push(bodyOf(p, k));
  renderer.show(list);
}

// Box k is released at k + 1 s, on every pallet; once boxes were dragged about, only when its place is free.
const due = (k, at) => k < BOXES.length && at >= (k + 1) * 240;
function release(at) {
  let changed = false;
  if (!touched) {
    for (let p = 0; p < scene.pallets; p++) if (due(out[p], at)) { engine.setEnabled(bodyOf(p, out[p]), true); out[p]++; changed = true; }
  } else if (!looking && at - looked >= 24 && out.some((k) => due(k, at))) {
    looking = true; looked = at;
    const mine = run;
    engine.read(['bodies', scene.numBodies * 80]).then(([bytes]) => {
      looking = false;
      if (mine !== run) return;
      const solids = boxesOf(new Float32Array(bytes));
      for (let p = 0; p < scene.pallets; p++) {
        if (!due(out[p], at)) continue;
        const next = solids[bodyOf(p, out[p])];
        const free = !solids.some((s, id) => id && inPlay(id) && apart(s, next) < 0.6 && overlap(s, next) > -0.001);
        if (free) { engine.setEnabled(bodyOf(p, out[p]), true); out[p]++; changed = true; }
      }
      if (changed) show();
    }, () => { looking = false; });
  }
  if (changed) show();
}

// ---- boxes on the processor, for picking and for free places
const inPlay = (id) => id > 0 && ((id - 1) % 20 === 0 || (id - 1) % 20 - 1 < out[Math.floor((id - 1) / 20)]);
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const apart = (a, b) => Math.hypot(a.c[0] - b.c[0], a.c[1] - b.c[1], a.c[2] - b.c[2]) - a.r - b.r + 0.6;
function boxesOf(f) {
  const solids = [];
  for (let i = 0; i < scene.numBodies; i++) {
    const b = 20 * i, h = scene.half[i], l = 1 / Math.hypot(f[b + 4], f[b + 5], f[b + 6], f[b + 7]);
    const x = f[b + 4] * l, y = f[b + 5] * l, z = f[b + 6] * l, w = f[b + 7] * l;
    solids.push({ c: [f[b], f[b + 1], f[b + 2]], h, r: Math.hypot(...h), axes: [[1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
      [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)]] });
  }
  return solids;
}
function overlap(a, b) {
  const d = b.c.map((x, k) => x - a.c[k]);
  let least = 1e30;
  const along = (n) => {
    let reach = -Math.abs(dot(d, n));
    for (let i = 0; i < 3; i++) reach += a.h[i] * Math.abs(dot(a.axes[i], n)) + b.h[i] * Math.abs(dot(b.axes[i], n));
    least = Math.min(least, reach);
  };
  for (let i = 0; i < 3; i++) { along(a.axes[i]); along(b.axes[i]); }
  for (const u of a.axes) for (const v of b.axes) {
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], l = Math.hypot(...n);
    if (l > 1e-6) along(n.map((x) => x / l));
  }
  return least;
}
// How far along a ray it enters a box (Infinity: it does not).
function hit({ from, dir }, box) {
  let near = 0, far = Infinity;
  for (let i = 0; i < 3; i++) {
    const n = box.axes[i], along = dot(dir, n), at = dot(box.c.map((x, k) => x - from[k]), n);
    if (Math.abs(along) < 1e-9) { if (Math.abs(at) > box.h[i]) return Infinity; continue; }
    const t0 = (at - box.h[i]) / along, t1 = (at + box.h[i]) / along;
    near = Math.max(near, Math.min(t0, t1)); far = Math.min(far, Math.max(t0, t1));
  }
  return near < far ? near : Infinity;
}

// ---- fingers and the mouse: one on a box drags it, elsewhere it turns the view; two (or the wheel) zoom and move it
const pointers = new Map();
let held = null, picking = 0, spread = 0, middle = null;
const at = (p) => { const r = canvas.getBoundingClientRect(); return [(p.x - r.left) / r.width, (p.y - r.top) / r.height, r.width / r.height]; };
const rayAt = (p) => camera.ray(...at(p));

async function pick(p) {
  const mine = ++picking, ray = rayAt(p), mineRun = run;
  const [bytes] = await engine.read(['bodies', scene.numBodies * 80]);
  if (mine !== picking || mineRun !== run || pointers.size !== 1) return;
  let body = 0, distance = Infinity;
  boxesOf(new Float32Array(bytes)).forEach((box, id) => {
    const t = inPlay(id) ? hit(ray, box) : Infinity;
    if (t < distance) { distance = t; body = id; }
  });
  p.picked = true;
  if (!body || (body - 1) % 20 === 0) return;   // (nothing, or a pallet: the view turns)
  const box = boxesOf(new Float32Array(bytes))[body], point = ray.from.map((x, k) => x + distance * ray.dir[k]);
  const from = point.map((x, k) => x - box.c[k]);
  held = { body, distance, pointer: p, grip: box.axes.map((n) => dot(from, n)), target: point };
  engine.startDrag(body, held.grip, BOXES[(body - 1) % 20 - 1].mass);
  engine.drag(point);
  touched = true; slow = false;
  el('hint').style.opacity = 0;
}
function letGo() {
  picking++;
  if (held) engine.endDrag();
  held = null;
}
const pair = () => { const [a, b] = [...pointers.values()]; return [Math.hypot(a.x - b.x, a.y - b.y), (a.x + b.x) / 2, (a.y + b.y) / 2]; };
canvas.addEventListener('pointerdown', (e) => {
  e.preventDefault();
  if (!engine) return;
  canvas.setPointerCapture(e.pointerId);
  const p = { x: e.clientX, y: e.clientY, button: e.button, picked: false };
  pointers.set(e.pointerId, p);
  if (pointers.size === 1) { if (e.button !== 1) pick(p).catch(() => {}); else p.picked = true; } else { letGo(); [spread, ...middle] = pair(); }
});
canvas.addEventListener('pointermove', (e) => {
  const p = pointers.get(e.pointerId);
  if (!p) return;
  const dx = e.clientX - p.x, dy = e.clientY - p.y;
  p.x = e.clientX; p.y = e.clientY;
  if (pointers.size === 2) {
    const [d, x, y] = pair();
    zoom(spread / Math.max(1, d));
    pan(x - middle[0], y - middle[1]);
    spread = d; middle = [x, y];
  } else if (p.picked && !held && pointers.size === 1) {
    if (p.button === 1 || p.button === 2 || e.shiftKey) pan(dx, dy);
    else { camera.yaw -= 0.35 * dx; camera.pitch = Math.max(-88, Math.min(20, camera.pitch - 0.3 * dy)); }
  }
});
const lift = (e) => { if (pointers.delete(e.pointerId)) letGo(); };
canvas.addEventListener('pointerup', lift);
canvas.addEventListener('pointercancel', lift);
canvas.addEventListener('contextmenu', (e) => e.preventDefault());
for (const type of ['touchstart', 'touchmove', 'gesturestart']) document.addEventListener(type, (e) => { if (e.target === canvas) e.preventDefault(); }, { passive: false });
canvas.addEventListener('wheel', (e) => { e.preventDefault(); zoom(Math.exp(0.0012 * Math.max(-120, Math.min(120, e.deltaY)))); }, { passive: false });
function zoom(by) { camera.distance = Math.max(0.25, Math.min(60, camera.distance * by)); }
function pan(dx, dy) {
  const { right, up } = camera.axes(), scale = 1.1 * camera.distance / canvas.clientHeight;
  camera.target = camera.target.map((t, k) => t + scale * (dy * up[k] - dx * right[k]));
  camera.target[2] = Math.max(0, camera.target[2]);
}

// ---- the frames
function frame(now) {
  requestAnimationFrame(frame);
  const seconds = Math.min(0.05, (now - last) / 1000);
  last = now;
  if (!engine || document.hidden || pace.inFlight >= 2) return;
  const ratio = Math.min(devicePixelRatio || 1, small ? 2 : 1.5);
  renderer.resize(Math.max(1, Math.round(canvas.clientWidth * ratio)), Math.max(1, Math.round(canvas.clientHeight * ratio)));

  if (slow && steps > 18 * 240) slow = false;   // (back to real time once it has landed)
  pending += seconds * 240 * (slow ? 0.25 : 1);
  // (as many steps as leave a picture to keep up with: many boxes then run slower than real time)
  const most = Math.max(1, Math.min(12, Math.floor(22 / pace.ms)));
  let count = Math.floor(pending + 0.5);
  if (count > most) { count = most; pending = count; }
  pending -= count;
  if (held) {
    const ray = rayAt(held.pointer);
    held.target = ray.from.map((x, k) => x + held.distance * ray.dir[k]);
    held.target[2] = Math.max(0.01, held.target[2]);
    engine.drag(held.target);
  }
  // (a release falls between two steps: those before it go to the GPU first)
  const submitted = performance.now();
  let left = count;
  while (left) {
    release(steps);
    const next = 240 - steps % 240, some = Math.min(left, next);
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    engine.encode(pass, some);
    pass.end();
    device.queue.submit([encoder.finish()]);
    steps += some; left -= some;
  }
  const encoder = device.createCommandEncoder();
  renderer.draw(encoder, camera, held && { grip: held.grip, body: held.body, target: held.target }, ratio);
  device.queue.submit([encoder.finish()]);
  pace.inFlight++;
  device.queue.onSubmittedWorkDone().then(() => {
    const done = performance.now();
    if (count) pace.ms += 0.1 * ((done - Math.max(submitted, pace.doneAt)) / count - pace.ms);
    pace.doneAt = done;
    pace.inFlight--;
  });
  if (seconds > 0) pace.speed += 0.04 * (count / 240 / seconds - pace.speed);
  if (!reading && count) {
    reading = true;
    const mine = run;
    engine.read(['ruler', 32]).then(([bytes]) => { reading = false; if (mine === run) { ruler = new Int32Array(bytes); readOut(); } }, () => { reading = false; });
  }
}

const mm = (id, units, deep = false) => {
  const none = units === undefined || units < -1.4 * 2 ** 30, metres = units / 2 ** 30, value = deep ? Math.max(0, metres) : -metres;
  el(id).textContent = none ? '-' : (value * 1e3).toFixed(4).replace('-', '\u2212');
  el(id).className = none ? 'none' : metres > 0 ? 'bad' : '';
};
function readOut() {
  mm('pair', ruler[1]); mm('any', ruler[0]); mm('deep', ruler[2], true);
  el('speed').textContent = slow ? 'slow motion' : `${Math.min(1, pace.speed).toFixed(2)} \u00d7 real time`;
}

el('bottom').addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  if (b.dataset.kind) kind = b.dataset.kind; else if (b.dataset.grid) side = +b.dataset.grid; else impact = b.dataset.start === 'impact';
  press();
  start().catch((error) => fail(error.message));
});
const press = () => {
  document.querySelectorAll('#kinds button, #grids button').forEach((b) => b.setAttribute('aria-pressed', b.dataset.kind ? b.dataset.kind === kind : +b.dataset.grid === side));
  el('count').textContent = `${side * side * 19} boxes`;
};

async function main() {
  try { ({ device } = await createDevice()); } catch { return fail('This page needs WebGPU: iOS 26 or later, or a recent Chrome, Edge or Safari.'); }
  let lost = false;
  device.lost.then((info) => { if (info.reason !== 'destroyed') { lost = true; const again = () => { if (!document.hidden) location.reload(); }; document.addEventListener('visibilitychange', again); again(); } });
  let shaderErrors = 0;
  device.onuncapturederror = (e) => { console.error(e.error.message); if (!shaderErrors++ && !lost) fail('The graphics processor refused a step of this page.'); };
  const bundle = await fetch(new URL('wgsl.json', import.meta.url)).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  lib = new KernelLibrary(device, KERNELS, new URL('./', import.meta.url), bundle);
  renderer = await Renderer.create(device, canvas, { shadowSize: small ? 1536 : 2048 });
  press();
  await start();
  el('load').hidden = true;
  el('top').hidden = el('bottom').hidden = false;
  window.demo = { get engine() { return engine; }, get steps() { return steps; }, get ruler() { return ruler && [...ruler]; }, get held() { return held; }, get out() { return out; }, get scene() { return scene; }, camera, pace };
  last = performance.now();
  requestAnimationFrame(frame);
}
main().catch((error) => { console.error(error); fail(error.message); });

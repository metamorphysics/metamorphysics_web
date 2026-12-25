// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// WebGPU bridge for Bullet 4 Example Browser (WebAssembly):
//   1. window.B4PT      — WebGPU TinyPathTracer (rendering backend, independent of physics, all examples)
//   2. window.B4WujiGPU — WebGPU Wuji Hand 2 parallel compute engine (physics backend, 1..32768 hands)

const params = new URLSearchParams(window.location.search);
const allowCpuWebGpu = params.get('cpu') === '1';
const isMobileViewport = window.matchMedia('(max-width: 900px), (pointer: coarse) and (max-width: 1024px)').matches;

function setToast(msg) {
  const el = document.getElementById('gpu-toast');
  if (!el) return;
  if (msg) {
    el.textContent = msg;
    el.classList.add('show');
  } else {
    el.classList.remove('show');
  }
}

function isSoftwareAdapter(adapter) {
  const info = adapter.info || {};
  return Boolean(
    info.isFallbackAdapter ||
    adapter.isFallbackAdapter ||
    /swiftshader|llvmpipe|software/i.test(`${info.vendor || ''} ${info.architecture || ''} ${info.description || ''}`)
  );
}

// ---------------------------------------------------------------------------
// 1. WebGPU Path Tracer (TinyPathTracer WGSL)
// ---------------------------------------------------------------------------
const ptState = {
  probed: false,
  supported: false,
  reason: 'Checking WebGPU...',
  enabled: false,
  compiling: false,
  ready: false,
  status: '',
  pt: null,
  initPromise: null,
  pending: null,
  sceneLoaded: false,
  userExposure: false,
  lastW: 0,
  lastH: 0,
};

function updateToastFromStates() {
  if (ptState.compiling && ptState.status) {
    setToast(ptState.status);
  } else if (wujiState.compiling && wujiState.status) {
    setToast(wujiState.status);
  } else {
    setToast(showcase?.status || '');
  }
}

async function ensurePtInit() {
  if (ptState.ready) return true;
  if (ptState.initPromise) return ptState.initPromise;
  const ptCanvas = document.getElementById('pt-canvas');
  if (!ptCanvas) return false;
  ptState.compiling = true;
  ptState.status = 'Compiling WebGPU path tracer...';
  updateToastFromStates();
  ptState.initPromise = (async () => {
    try {
      const ver = document.documentElement.getAttribute('data-ver') || '';
      const q = ver ? `?v=${ver}` : '';
      const { WebGPUPathTracer } = await import(`./pathtracer/pathtracer.js${q}`);
      const pt = await WebGPUPathTracer.create(ptCanvas, './pathtracer/shaders', (title, detail, frac) => {
        const pct = Math.round((frac || 0) * 100);
        ptState.status = `WebGPU Path Tracer (${pct}%): ${detail || title || 'compiling...'}`;
        updateToastFromStates();
      });
      if (isMobileViewport) {
        pt.settings.renderScale = 0.65;
        pt.settings.atrousPasses = 3;
        pt.settings.specAtrousPasses = 2;
      } else {
        pt.settings.renderScale = 0.75;
      }
      ptState.pt = pt;
      ptState.lastW = ptState.lastH = 0;
      ptState.supported = true;
      ptState.reason = '';
      pt.device.lost.then(info => {
        if (ptState.pt !== pt) return;
        ptState.pt = null;
        ptState.supported = ptState.enabled = ptState.ready = ptState.sceneLoaded = false;
        ptState.reason = info.message || 'WebGPU device lost';
        ptCanvas.style.display = 'none';
        if (showcase) failShowcase(ptState.reason);
      });
      pt.device.addEventListener('uncapturederror', event => {
        if (ptState.pt === pt && showcase) failShowcase(event.error.message);
      });
      ptState.ready = true;
      ptState.compiling = false;
      ptState.status = '';
      ptState.sceneLoaded = false;
      ptCanvas.style.display = ptState.enabled && !showcase ? 'block' : 'none';
      updateToastFromStates();
      return true;
    } catch (e) {
      console.warn('[B4PT] WebGPU path tracer unavailable:', e);
      ptState.supported = false;
      ptState.enabled = false;
      ptState.compiling = false;
      ptState.ready = false;
      ptState.reason = e?.message || 'WebGPU path tracer failed to initialize';
      ptState.status = '';
      ptCanvas.style.display = 'none';
      updateToastFromStates();
      return false;
    } finally {
      ptState.initPromise = null;
    }
  })();
  return ptState.initPromise;
}

// The browser owns navigation and the camera. Keep large static scenes in JS
// so WebGPU can build the acceleration structures without copying via Wasm.
const action = document.getElementById('scene-action');
let showcase = null;

function stopShowcase() {
  if (!showcase) return;
  showcase.controller.abort();
  if (showcase.settings && ptState.pt) Object.assign(ptState.pt.settings, showcase.settings);
  const previous = showcase.previous;
  ptState.sceneLoaded = false;
  showcase = null;
  if (previous !== undefined) window.B4PT.setEnabled(previous);
  action.hidden = true;
  action.replaceChildren();
  updateToastFromStates();
}

function failShowcase(reason) {
  if (!showcase || showcase.failed) return;
  const request = showcase;
  request.failed = true;
  request.controller.abort();
  request.status = '';
  ptState.sceneLoaded = false;
  window.B4PT.setCanvasVisible(false);
  action.textContent = 'This example requires the WebGPU path tracer. ' + reason;
  const retry = document.createElement('button');
  retry.textContent = 'Retry WebGPU';
  retry.onclick = () => {
    if (request === showcase) startShowcase(...request.args, true);
  };
  action.append(document.createElement('br'), retry);
  action.hidden = false;
  updateToastFromStates();
}

function resetShowcaseCamera(index) {
  if (!showcase) return;
  showcase.view = index;
  const scene = showcase.scene;
  if (!scene) return;
  const key = ['front', 'wide', 'detail', 'caustics'][index];
  showcase.camera = scene.cornellCameras?.[key] || scene.orbitCamera;
  if (ptState.pt) {
    ptState.pt.settings.nearClip = showcase.camera.distance * 0.01;
    ptState.pt.settings.farClip = showcase.camera.distance * 100;
    ptState.pt.resetHistory(false);
  }
}

function uploadShowcase() {
  if (!showcase?.scene || !ptState.enabled || !ptState.ready || ptState.sceneLoaded) return;
  const pt = ptState.pt;
  try {
    showcase.settings = { ...pt.settings };
    pt.loadScene(showcase.scene);
    const distance = showcase.scene.orbitCamera.distance;
    pt.settings.nearClip = distance * 0.01;
    pt.settings.farClip = distance * 100;
    if (isMobileViewport) {
      pt.settings.coatSamples = 1;
      pt.settings.specBounces = Math.min(pt.settings.specBounces, 8);
    }
    ptState.sceneLoaded = true;
  } catch (error) {
    failShowcase(error.message || 'Could not upload this scene to the GPU.');
  }
}

async function startShowcase(id, variant, glassPieces, offline, retry = false) {
  stopShowcase();
  const request = { args: [id, variant, glassPieces, offline], controller: new AbortController(),
                    view: 0, status: 'Checking WebGPU…' };
  showcase = request;
  ptState.sceneLoaded = false;
  window.B4PT.setCanvasVisible(false);
  updateToastFromStates();
  // The probe can finish after the initial sample is selected. Keep the
  // physics renderer preference and check WebGPU before fetching any assets.
  await gpuProbe;
  if (showcase !== request) return;
  request.previous = ptState.enabled;
  if (!ptState.supported && !retry) return failShowcase(ptState.reason);
  ptState.enabled = true;
  const ready = await ensurePtInit();
  if (showcase !== request || request.failed) return;
  if (!ready) return failShowcase(ptState.reason);
  request.status = 'Preparing scene…';
  updateToastFromStates();
  try {
    const ver = document.documentElement.dataset.ver || '';
    const { MODELS, loadModel } = await import('./pathtracer/scenes.js?v=' + ver);
    if (showcase !== request || request.failed) return;
    const model = { ...MODELS.find(m => m.id === id), glassPieces };
    if (id === 'cornell') model.obj = variant + '.obj';
    const progress = (label, detail) => {
      if (showcase !== request || request.failed) return;
      request.status = detail || label;
      updateToastFromStates();
    };
    progress('Loading ' + model.label);
    const scene = await loadModel(model, progress, request.controller.signal, offline);
    if (showcase !== request || request.failed) return;
    request.scene = scene;
    request.status = '';
    uploadShowcase();
    resetShowcaseCamera(request.view);
    updateToastFromStates();
  } catch (error) {
    if (showcase !== request || request.failed) return;
    request.status = 'Could not load ' + id + ': ' + error.message;
    console.warn('Scene load failed', error);
    updateToastFromStates();
  }
}

window.B4PT = {
  startShowcase, stopShowcase, resetShowcaseCamera,
  showcaseReady: () => Boolean(showcase && ptState.sceneLoaded),
  takeShowcaseCamera: () => {
    const camera = showcase?.camera || null;
    if (showcase) showcase.camera = null;
    return camera;
  },
  setEnvironment: (rotation, scale) => {
    if (!showcase?.scene || !ptState.sceneLoaded) return;
    const l = ptState.pt.sceneState.lights;
    if (l.envRotation === rotation && l.envScale === scale) return;
    l.envRotation = rotation;
    l.envScale = scale;
    ptState.pt.resetHistory(false);
  },
  isSupported: () => (ptState.supported ? 1 : 0),
  isEnabled: () => (ptState.enabled ? 1 : 0),
  isReady: () => (ptState.ready ? 1 : 0),
  isCompiling: () => (ptState.compiling ? 1 : 0),
  statusText: () => ptState.status || (ptState.supported ? '' : ptState.reason),
  setCanvasVisible: (vis) => {
    const ptCanvas = document.getElementById('pt-canvas');
    if (ptCanvas) ptCanvas.style.display = vis ? 'block' : 'none';
  },
  setEnabled: (flag) => {
    if (showcase) return;
    const want = Boolean(flag);
    if (want && !ptState.supported) return;
    ptState.enabled = want;
    const ptCanvas = document.getElementById('pt-canvas');
    if (want) {
      if (ptState.ready && ptCanvas) {
        ptCanvas.style.display = 'block';
        ptState.pt?.resetHistory(false);
      } else {
        ensurePtInit();
      }
    } else if (ptCanvas) {
      ptCanvas.style.display = 'none';
    }
    updateToastFromStates();
  },
  beginScene: (upAxis, bgR, bgG, bgB, lx, ly, lz) => {
    ptState.pending = {
      upAxis,
      bg: [bgR, bgG, bgB],
      light: [lx, ly, lz],
      textures: [],
      shapes: [],
    };
  },
  addTexture: (rgbaPtr, w, h) => {
    if (!ptState.pending || !window.Module?.HEAPU8) return;
    const len = w * h * 4;
    const rgba = new Uint8Array(Module.HEAPU8.buffer, rgbaPtr >>> 0, len).slice();
    ptState.pending.textures.push({ width: w, height: h, rgba, filter: 1 });
  },
  addShape: (vertsPtr, numVerts, idxPtr, numIndices, texIdx, matKind, param, coat, coatFuzz, coatGrazing) => {
    if (!ptState.pending || !window.Module?.HEAPF32 || !window.Module?.HEAP32) return;
    const vertices = (vertsPtr && numVerts > 0)
      ? new Float32Array(Module.HEAPF32.buffer, vertsPtr >>> 0, numVerts * 9).slice()
      : new Float32Array(0);
    const indices = (idxPtr && numIndices > 0)
      ? new Int32Array(Module.HEAP32.buffer, idxPtr >>> 0, numIndices).slice()
      : new Int32Array(0);
    ptState.pending.shapes.push({
      kind: 'mesh',
      vertices,
      indices,
      texture: texIdx,
      material: matKind,
      param,
      coat,
      coatFuzz,
      coatGrazing,
    });
  },
  finishScene: (instPtr, numInstances) => {
    if (!ptState.ready || !ptState.pt || !ptState.pending || !window.Module?.HEAPF32) return;
    const f = Module.HEAPF32;
    // The dashboard grids can place the transform buffer above the 2 GiB boundary.
    const base = instPtr >>> 2;
    const instances = new Array(numInstances);
    for (let i = 0; i < numInstances; i++) {
      const o = base + i * 16;
      instances[i] = {
        shape: Math.round(f[o + 0]),
        pos: [f[o + 1], f[o + 2], f[o + 3]],
        orn: [f[o + 4], f[o + 5], f[o + 6], f[o + 7]],
        scale: [f[o + 8], f[o + 9], f[o + 10]],
        color: [f[o + 11], f[o + 12], f[o + 13], f[o + 14]],
      };
    }
    const p = ptState.pending;
    const up = p.upAxis === 2 ? [0, 0, 1] : [0, 1, 0];
    const isWhiteStudio = p.bg[0] > 0.88 && p.bg[1] > 0.88 && p.bg[2] > 0.88;
    let lights;
    if (isWhiteStudio) {
      // Seamless white studio + softbox (matching pybullet.org/metamorphysics Wuji look)
      const size = 0.8;
      const rad = 12.0;
      lights = {
        up,
        skyZenith: [0.80, 0.80, 0.81],
        skyHorizon: [0.90, 0.90, 0.905],
        skyGround: [0.55, 0.55, 0.55],
        bgOn: true,
        bg: [
          [0.96, 0.96, 0.965],
          [0.96, 0.96, 0.965],
          [0.90, 0.90, 0.905],
          [0.90, 0.90, 0.905],
        ],
        lampOn: true,
        lampSeen: false,
        lampQ: p.upAxis === 2 ? [0.10 - 0.5 * size, -0.25 - 0.5 * size, 1.30] : [-0.4, 2.2, -0.4],
        lampU: p.upAxis === 2 ? [0, size, 0] : [size, 0, 0],
        lampV: p.upAxis === 2 ? [size, 0, 0] : [0, 0, size],
        lampEmit: [rad, rad, 0.98 * rad],
      };
      if (!ptState.userExposure) ptState.pt.settings.exposure = 0.72;
    } else {
      const lLen = Math.hypot(p.light[0], p.light[1], p.light[2]) || 1;
      lights = {
        up,
        // Match TinyPathTracer's daylight for physics scenes. The marble
        // floor reflects both the sky and the directional light.
        skyZenith: [0.28, 0.38, 0.58],
        skyHorizon: [0.62, 0.66, 0.72],
        skyGround: [0.22, 0.21, 0.20],
        sunOn: true,
        sunDir: [p.light[0] / lLen, p.light[1] / lLen, p.light[2] / lLen],
        sunRadiance: [0.95, 0.90, 0.82],
        sunDisk: [7.60, 7.20, 6.56],
        bgOn: false,
        lampOn: false,
      };
      if (!ptState.userExposure) ptState.pt.settings.exposure = 0.95;
    }
    ptState.pt.loadScene({
      textures: p.textures,
      shapes: p.shapes,
      instances,
      lights,
    });
    ptState.pending = null;
    ptState.sceneLoaded = true;
  },
  updateInstances: (instPtr, numInstances) => {
    if (!ptState.ready || !ptState.pt || !ptState.sceneLoaded || !window.Module?.HEAPF32) return;
    const f = Module.HEAPF32;
    const base = instPtr >>> 2;
    ptState.pt.updateInstances((insts) => {
      const n = Math.min(numInstances, insts.length);
      for (let i = 0; i < n; i++) {
        const o = base + i * 16;
        const dst = insts[i];
        dst.pos[0] = f[o + 1]; dst.pos[1] = f[o + 2]; dst.pos[2] = f[o + 3];
        dst.orn[0] = f[o + 4]; dst.orn[1] = f[o + 5]; dst.orn[2] = f[o + 6]; dst.orn[3] = f[o + 7];
        dst.scale[0] = f[o + 8]; dst.scale[1] = f[o + 9]; dst.scale[2] = f[o + 10];
      }
    });
  },
  render: (ex, ey, ez, tx, ty, tz, ux, uy, uz, fovYDeg, cssW, cssH, moved) => {
    if (!ptState.ready || !ptState.pt || !ptState.sceneLoaded) return;
    const ptCanvas = document.getElementById('pt-canvas');
    if (ptCanvas && ptCanvas.style.display !== 'block') ptCanvas.style.display = 'block';
    const dpr = Math.min(window.devicePixelRatio || 1, isMobileViewport ? 1.25 : 1.5);
    const w = Math.max(64, Math.round(cssW * dpr));
    const h = Math.max(64, Math.round(cssH * dpr));
    try {
      if (w !== ptState.lastW || h !== ptState.lastH) {
        ptState.pt.resize(w, h);
        ptState.lastW = w;
        ptState.lastH = h;
      }
      ptState.pt.render({ eye: [ex, ey, ez], target: [tx, ty, tz], up: [ux, uy, uz], fovY: fovYDeg }, Boolean(moved));
    } catch (error) {
      if (!showcase) throw error;
      failShowcase(error.message || 'Unable to trace this frame.');
    }
  },
  getScale: () => ptState.pt?.settings.renderScale ?? 0.75,
  setScale: (v) => {
    if (!ptState.pt) return;
    ptState.pt.settings.renderScale = Math.max(0.25, Math.min(1.0, v));
    if (ptState.lastW > 0 && ptState.lastH > 0) ptState.pt.resize(ptState.lastW, ptState.lastH);
  },
  getExposure: () => ptState.pt?.settings.exposure ?? 0.9,
  setExposure: (v) => {
    if (!ptState.pt) return;
    ptState.userExposure = true;
    ptState.pt.settings.exposure = Math.max(0.1, Math.min(4.0, v));
  },
  getTonemap: () => ptState.pt?.settings.tonemap ?? 1,
  setTonemap: (v) => { if (ptState.pt) ptState.pt.settings.tonemap = v | 0; },
  getDenoise: () => (ptState.pt?.settings.denoise ? 1 : 0),
  setDenoise: (v) => { if (ptState.pt) ptState.pt.settings.denoise = Boolean(v); },
  getTaa: () => (ptState.pt?.settings.taa ? 1 : 0),
  setTaa: (v) => { if (ptState.pt) ptState.pt.settings.taa = Boolean(v); },
  getSharc: () => (ptState.pt?.settings.sharcEnabled ? 1 : 0),
  setSharc: (v) => { if (ptState.pt) ptState.pt.settings.sharcEnabled = Boolean(v); },
};

// ---------------------------------------------------------------------------
// 2. WebGPU Physics Engine for Wuji Hand 2 (up to 32,768 parallel hands)
// ---------------------------------------------------------------------------
const handsQuery = parseInt(params.get('hands') || '16', 10);
const wujiState = {
  supported: false,
  reason: 'Checking WebGPU...',
  enabled: false,
  compiling: false,
  ready: false,
  status: '',
  hands: [1, 4, 16, 64, 256, 1024, 4096, 16384, 32768].includes(handsQuery) ? handsQuery : 16,
  seed: 2027,
  trainCfg: false,
  kernels: null,
  sim: null,
  simHands: 0,
  drawn: 0,
  poses: null,
  posesPending: false,
  countersPending: false,
  stats: new Float64Array(6), // goalsTotal, goalsPerMin, drops, episodes, oriErr, steps
  stepCounter: 0,
  initPromise: null,
};

function requestWujiPoses() {
  if (wujiState.posesPending || !wujiState.sim) return;
  wujiState.posesPending = true;
  const s = wujiState.sim;
  s.poses(wujiState.drawn)
    .then((p) => { if (s === wujiState.sim) wujiState.poses = p; })
    .catch(() => {})
    .finally(() => { wujiState.posesPending = false; });
}

function requestWujiCounters() {
  if (wujiState.countersPending || !wujiState.sim) return;
  wujiState.countersPending = true;
  const s = wujiState.sim;
  s.counters()
    .then((c) => {
      if (s !== wujiState.sim) return;
      const mins = Math.max(1e-6, c.steps * s.k.stepDt / 60.0);
      const gpm = c.total.goalsTotal / (mins * Math.max(1, c.numWorlds));
      let oriSum = 0;
      for (let i = 0; i < c.numWorlds; i++) oriSum += c.arrays.oriError[i];
      wujiState.stats[0] = c.total.goalsTotal;
      wujiState.stats[1] = gpm;
      wujiState.stats[2] = c.total.drops;
      wujiState.stats[3] = c.total.episodes;
      wujiState.stats[4] = oriSum / Math.max(1, c.numWorlds);
      wujiState.stats[5] = c.steps;
    })
    .catch(() => {})
    .finally(() => { wujiState.countersPending = false; });
}

async function ensureWujiSim() {
  if (wujiState.ready && wujiState.sim && wujiState.simHands === wujiState.hands) return true;
  if (wujiState.initPromise) return wujiState.initPromise;
  wujiState.compiling = true;
  wujiState.ready = false;
  wujiState.status = wujiState.kernels
    ? `Starting ${wujiState.hands} Wuji hands on WebGPU...`
    : 'Compiling WebGPU Wuji Hand kernels (cached after first visit)...';
  updateToastFromStates();
  wujiState.initPromise = (async () => {
    try {
      const ver = document.documentElement.getAttribute('data-ver') || '';
      const q = ver ? `?v=${ver}` : '';
      const { WujiGpuKernels, WujiGpuSim } = await import(`./wuji_gpu/wuji_gpu.js${q}`);
      if (!wujiState.kernels) {
        wujiState.kernels = await WujiGpuKernels.create({
          onProgress: (text, frac) => {
            const pct = Math.round((frac || 0) * 100);
            wujiState.status = `WebGPU Physics (${pct}%): ${text}`;
            updateToastFromStates();
          },
        });
        wujiState.kernels.device.lost.then((info) => {
          wujiState.supported = false;
          wujiState.enabled = false;
          wujiState.ready = false;
          wujiState.reason = `WebGPU device lost: ${info.message}`;
        });
      }
      const targetHands = wujiState.hands;
      const old = wujiState.sim;
      const sim = await WujiGpuSim.create({ numWorlds: targetHands, kernels: wujiState.kernels });
      sim.useTrainParams(wujiState.trainCfg);
      sim.reset(wujiState.seed);
      wujiState.sim = sim;
      wujiState.simHands = targetHands;
      wujiState.poses = null;
      wujiState.stats.fill(0);
      wujiState.ready = true;
      wujiState.compiling = false;
      wujiState.status = '';
      if (old) setTimeout(() => old.destroy(), 1500);
      requestWujiPoses();
      updateToastFromStates();
      return true;
    } catch (e) {
      console.warn('[B4WujiGPU] WebGPU physics failed:', e);
      wujiState.supported = false;
      wujiState.enabled = false;
      wujiState.ready = false;
      wujiState.compiling = false;
      wujiState.reason = e?.message || 'WebGPU physics unavailable';
      wujiState.status = '';
      updateToastFromStates();
      return false;
    } finally {
      wujiState.initPromise = null;
      if (!wujiState.compiling) {
        wujiState.status = '';
        updateToastFromStates();
      }
      if (wujiState.enabled && wujiState.ready && wujiState.simHands !== wujiState.hands) {
        ensureWujiSim();
      }
    }
  })();
  return wujiState.initPromise;
}

window.B4WujiGPU = {
  isSupported: () => (wujiState.supported ? 1 : 0),
  isEnabled: () => (wujiState.enabled ? 1 : 0),
  isReady: () => (wujiState.ready && wujiState.sim && wujiState.simHands === wujiState.hands ? 1 : 0),
  isCompiling: () => (wujiState.compiling ? 1 : 0),
  numHands: () => wujiState.hands,
  statusText: () => wujiState.status || (wujiState.supported ? '' : wujiState.reason),
  setEnabled: (flag) => {
    const want = Boolean(flag);
    if (want && !wujiState.supported) return;
    wujiState.enabled = want;
    if (want) ensureWujiSim();
    updateToastFromStates();
  },
  setHands: (n) => {
    const clamped = Math.max(1, Math.min(32768, n | 0));
    if (wujiState.hands === clamped) return;
    wujiState.hands = clamped;
    if (wujiState.enabled) ensureWujiSim();
  },
  reset: (seed, trainCfg, drawn) => {
    wujiState.drawn = drawn;
    wujiState.seed = seed >>> 0;
    wujiState.trainCfg = Boolean(trainCfg);
    if (wujiState.sim && wujiState.simHands === wujiState.hands) {
      wujiState.sim.useTrainParams(wujiState.trainCfg);
      wujiState.sim.reset(wujiState.seed);
      wujiState.stats.fill(0);
      requestWujiPoses();
    } else if (wujiState.enabled) {
      ensureWujiSim();
    }
  },
  step: (n) => {
    if (!wujiState.ready || !wujiState.sim || wujiState.simHands !== wujiState.hands) return;
    if (n > 0) {
      wujiState.sim.step(n);
      wujiState.stepCounter += n;
    }
    requestWujiPoses();
    if (wujiState.stepCounter % 15 === 0 || wujiState.stepCounter <= 2) requestWujiCounters();
  },
  copyPoses: (dstPtr, maxFloats) => {
    if (!wujiState.poses || !window.Module?.HEAPF32) return 0;
    const n = Math.min(wujiState.poses.length, maxFloats);
    Module.HEAPF32.set(wujiState.poses.subarray(0, n), dstPtr >>> 2);
    return n;
  },
  copyStats: (dstPtr) => {
    if (!window.Module?.HEAPF64) return;
    Module.HEAPF64.set(wujiState.stats, dstPtr >>> 3);
  },
  setPull: (world, lx, ly, lz, tx, ty, tz) => {
    if (wujiState.sim) wujiState.sim.setPull({ world: world | 0, local: [lx, ly, lz], target: [tx, ty, tz] });
  },
  clearPull: () => {
    if (wujiState.sim) wujiState.sim.setPull(null);
  },
};

// ---------------------------------------------------------------------------
// 3. Probe WebGPU once at startup & honor URL defaults (?render=, ?physics=)
// ---------------------------------------------------------------------------
const gpuProbe = (async function probeWebGpu() {
  if (!navigator.gpu) {
    ptState.reason = 'WebGPU is unavailable in this browser.';
    wujiState.reason = 'No WebGPU in this browser (using CPU Wasm)';
    ptState.probed = true;
    return;
  }
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      ptState.reason = 'No WebGPU adapter found. Check that hardware acceleration is enabled.';
      wujiState.reason = 'No WebGPU GPU adapter found';
      ptState.probed = true;
      return;
    }
    const sw = isSoftwareAdapter(adapter);
    if (sw && !allowCpuWebGpu) {
      ptState.reason = 'Software WebGPU detected (add ?cpu=1 to force)';
      wujiState.reason = 'Software WebGPU detected (add ?cpu=1 to force)';
      ptState.probed = true;
      return;
    }
    ptState.supported = true;
    ptState.reason = '';

    const maxSB = adapter.limits?.maxStorageBuffersPerShaderStage || 0;
    if (maxSB >= 9) {
      wujiState.supported = true;
      wujiState.reason = '';
    } else {
      wujiState.reason = `GPU binds ${maxSB} storage buffers (Wuji WebGPU needs 9)`;
    }
    ptState.probed = true;

    // Physics examples start in WebGL 2. Path Tracer scenes request WebGPU separately.
    const renderParam = params.get('render') || params.get('backend');
    const wantPt = renderParam === 'pathtracer' || renderParam === 'webgpu';
    if (wantPt && ptState.supported) {
      ptState.enabled = true;
      ensurePtInit();
    }

    // Default physics: CPU (instant frame 0), or WebGPU if ?physics=webgpu / ?physics=gpu
    const physParam = params.get('physics');
    if ((physParam === 'webgpu' || physParam === 'gpu') && wujiState.supported) {
      wujiState.enabled = true;
      ensureWujiSim();
    }
  } catch (e) {
    ptState.reason = e?.message || 'WebGPU probe failed';
    wujiState.reason = ptState.reason;
    ptState.probed = true;
  }
})();

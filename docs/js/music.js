// "Whoops, Snow!" (music.py), an original tune made from notes: faster and fuller on the way down, muffled while the duck lies
// in the snow, ticking when the clock runs out. Every sound is made once, here; the browser only mixes them.
const SLOW = 112, FAST = 172, LONGEST = { whistle: 0.56, tuba: 0.28, slide: 0.8 };
// 16 bars of 4 beats: [sixteenth it starts on, how many it lasts, note]
const TUNE = [
  [[0, 2, 76], [3, 1, 79], [4, 2, 76], [7, 1, 72], [8, 2, 74], [10, 2, 76], [12, 3, 67]],
  [[0, 2, 77], [3, 1, 81], [4, 2, 77], [7, 1, 74], [8, 2, 76], [10, 2, 74], [12, 3, 72]],
  [[0, 1, 72], [2, 1, 72], [4, 1, 76], [6, 2, 81], [9, 1, 79], [10, 2, 76], [13, 1, 74], [14, 2, 72]],
  [[0, 3, 74], [4, 1, 67], [6, 1, 69], [7, 1, 71], [8, 7, "slide"]],
  [[0, 2, 76], [3, 1, 79], [4, 2, 76], [7, 1, 72], [8, 2, 74], [10, 2, 76], [12, 3, 79]],
  [[0, 2, 81], [3, 1, 84], [4, 2, 81], [7, 1, 77], [8, 2, 79], [10, 2, 77], [12, 3, 74]],
  [[0, 1, 76], [2, 1, 79], [3, 1, 76], [5, 1, 72], [6, 2, 74], [9, 1, 77], [10, 2, 74], [13, 1, 71], [14, 2, 74]],
  [[0, 4, 72], [6, 1, 67], [7, 1, 67], [8, 2, 72], [12, 2, "hey"]],
  [[0, 3, 81], [4, 3, 84], [8, 1, 83], [9, 1, 81], [10, 2, 76], [14, 1, 76], [15, 1, 79]],
  [[0, 3, 77], [4, 3, 81], [8, 1, 79], [9, 1, 77], [10, 2, 72], [14, 1, 72], [15, 1, 74]],
  [[0, 3, 76], [4, 3, 79], [8, 1, 77], [9, 1, 76], [10, 2, 72], [13, 1, 69], [14, 2, 72]],
  [[0, 2, 74], [3, 1, 76], [4, 2, 74], [7, 1, 71], [8, 7, "slide"]],
  [[0, 3, 81], [4, 3, 84], [8, 1, 86], [9, 1, 84], [10, 2, 81], [14, 1, 81], [15, 1, 83]],
  [[0, 3, 84], [4, 3, 81], [8, 1, 79], [9, 1, 77], [10, 2, 81], [14, 1, 77], [15, 1, 76]],
  [[0, 1, 74], [1, 1, 76], [2, 2, 77], [4, 1, 76], [5, 1, 77], [6, 2, 79], [8, 1, 77], [9, 1, 79], [10, 2, 81], [12, 4, 83]],
  [[0, 2, 84], [4, 2, 79], [8, 2, 72], [12, 2, "hey"]]];
const CHORDS = [[60, [0, 4, 7]], [65, [0, 4, 7]], [57, [0, 3, 7]], [67, [0, 4, 10]], [60, [0, 4, 7]], [65, [0, 4, 7]], [67, [0, 4, 10]], [60, [0, 4, 7]], [57, [0, 3, 7]], [65, [0, 4, 7]], [60, [0, 4, 7]], [67, [0, 4, 10]], [57, [0, 3, 7]], [65, [0, 4, 7]], [67, [0, 4, 10]], [60, [0, 4, 7]]];
const BASS = [[0, 0], [3, 0], [6, 7], [8, 0], [10, 12], [11, 7], [14, 7]];           // [sixteenth, above the chord's root]

class Band {
  constructor() {
    this.rate = 32000; this.kept = new Map(); let s = 7; this.random = () => (s = s * 48271 % 2147483647) / 1073741823.5 - 1;
    this.todo = [];                              // everything the tune needs: made one by one while nobody waits for it
    for (const up of [0, 2]) {
      for (const b of TUNE) for (const [, , n] of b) if (typeof n === "string") this.todo.push([n, 60 + up]); else this.todo.push(["marimba", n + up], ["whistle", n + up], ["marimba", n + up + 12]);
      for (const [root, chord] of CHORDS) { for (const k of chord) this.todo.push(["pluck", root + k + up], ["pluck", root + 12 + k + up], ["pluck", root + 24 + k + up]); for (const [, k] of BASS) this.todo.push(["tuba", root - 24 + k % 12 + up]); }
    }
    for (const k of ["bells", "kick", "clap", "tick", "click", "lock"]) this.todo.push([k, 0]);
    this.todo = this.todo.filter((a, i) => this.todo.findIndex((b) => a[0] === b[0] && a[1] === b[1]) === i).reverse();
  }
  prepare() { if (this.todo.length) this.get(...this.todo.pop()); }
  get(kind, midi) {                              // (long enough for the slowest beat; play() ends it earlier)
    const key = kind + midi;
    let b = this.kept.get(key);
    if (!b) { const x = this[kind](440 * 2 ** ((midi - 69) / 12), LONGEST[kind] ?? 0.5); b = new AudioBuffer({ length: x.length, numberOfChannels: 1, sampleRate: this.rate }); b.copyToChannel(x, 0); this.kept.set(key, b); }
    return b;
  }
  make(seconds, f) { const n = Math.floor(this.rate * seconds), x = new Float32Array(n); for (let i = 0; i < n; ++i) x[i] = f(i / this.rate, i / n); return x; }
  tone(f, partials, s) { const p = partials.filter(([k]) => f * k < 0.45 * this.rate); return (t) => { let y = 0; for (const [k, a, q] of p) y += a * Math.sin(2 * Math.PI * f * k * t) * Math.exp(-t * q / s); return y; }; }
  decay(length, s) { return (t) => Math.exp(-t / s) * Math.min(1, t / 0.003) * Math.min(1, Math.max(0, length - t) / 0.004); }
  marimba(f) { const y = this.tone(f, [[1, 1, 1], [4, 0.30, 4], [9.2, 0.10, 12]], 0.16), d = this.decay(0.45, 0.6); return this.make(0.45, (t) => y(t) * d(t)); }
  whistle(f, s) { const n = 0.9 * s + 0.05; return this.make(n, (t) => { const p = 2 * Math.PI * f * t + 0.2 * Math.sin(2 * Math.PI * 5.5 * t) * Math.min(1, t / 0.15); return (Math.sin(p) + 0.12 * Math.sin(2 * p)) * Math.min(1, t / 0.02) * Math.min(1, (n - t) / 0.04); }); }
  pluck(f) { const y = this.tone(f, [[1, 1, 1], [2, 0.5, 1.6], [3, 0.33, 2.2], [4, 0.2, 3], [5, 0.12, 4]], 0.07), d = this.decay(0.22, 0.3); return this.make(0.22, (t) => y(t) * d(t)); }
  tuba(f, s) { const n = 0.8 * s + 0.06, y = this.tone(f, [[1, 1, 1], [2, 0.55, 1.5], [3, 0.30, 2], [4, 0.12, 3]], 0.35), d = this.decay(n, 0.5); return this.make(n, (t) => y(t) * d(t)); }
  slide(f, s) {                                  // whoops: up, and all the way down
    let p = 0;
    return this.make(s, (t, u) => {
      const g = 3 * f * 2 ** ((u < 0.18 ? 5 * Math.sin(Math.PI / 2 * u / 0.18) : 5 - 24 * ((u - 0.18) / 0.82) ** 1.3) / 12);
      p += 2 * Math.PI * g * (1 + 0.012 * Math.sin(2 * Math.PI * 7 * t)) / this.rate;
      return (Math.sin(p) + 0.25 * Math.sin(2 * p) + 0.12 * Math.sin(3 * p)) * Math.min(1, u / 0.04) * Math.min(1, (1 - u) / 0.15);
    });
  }
  noise(low, high) {                             // between two pitches, loudest about 1
    let a = 0, b = 0, c = 0, e = 0;
    const kl = 1 - Math.exp(-2 * Math.PI * low / this.rate), kh = 1 - Math.exp(-2 * Math.PI * Math.min(high, 0.45 * this.rate) / this.rate);
    return () => { const x = this.random(); a += kh * (x - a); b += kl * (a - b); const y = a - b; c += kh * (y - c); e += kl * (c - e); return 1.6 * (c - e); };
  }
  kick() { const d = this.decay(0.16, 0.06); return this.make(0.16, (t) => Math.sin(2 * Math.PI * (48 * t + 5.2 * (1 - Math.exp(-t / 0.028)))) * d(t)); }
  clap() { const n = this.noise(900, 6000); return this.make(0.14, (t) => n() * (Math.exp(-t / 0.035) + 0.6 * Math.exp(-Math.abs(t - 0.012) / 0.003)) * Math.min(1, (0.14 - t) / 0.01)); }
  bells() { const n = this.noise(6000, 14000), d = this.decay(0.10, 0.035); return this.make(0.10, (t) => (0.5 * n() + [5230, 6470, 7810].reduce((a, q) => a + Math.sin(2 * Math.PI * q * t), 0) / 6) * d(t)); }
  tick() { const y = this.tone(1900, [[1, 1, 1], [2.7, 0.5, 2]], 0.012); return this.make(0.05, y); }
  hey(f) { const ys = [2, 2.52, 3, 4].map((k) => this.tone(k * f, [[1, 1, 1], [2, 0.6, 1], [3, 0.4, 1.5], [4, 0.2, 2]], 0.12)), d = this.decay(0.22, 0.2); return this.make(0.22, (t) => ys.reduce((a, y) => a + y(t), 0) * d(t) / 3); }
  wood(t) { return [[2350, 0.7, 0.004], [1180, 0.6, 0.007], [420, 0.5, 0.010]].reduce((a, [f, l, s]) => a + l * Math.sin(2 * Math.PI * f * t) * Math.exp(-t / s), 0); }
  click() { const n = this.noise(2500, 12000); return this.make(0.045, (t) => 0.55 * (this.wood(t) + 0.6 * n() * Math.exp(-t / 0.0012)) * Math.min(1, (0.045 - t) / 0.005)); }
  lock() { const n = this.noise(2500, 12000); return this.make(0.10, (t) => 0.55 * [[0, 0.8], [0.030, 1]].reduce((a, [at, l]) => a + (t >= at ? l * (0.7 * this.wood(t - at) + 0.4 * n() * Math.exp(-(t - at) / 0.0012)) : 0), 0) * Math.min(1, (0.10 - t) / 0.01)); }
}

export class Sound {
  constructor() { this.ctx = null; this.band = globalThis.AudioBuffer ? new Band() : null; this.on = true; this.beat = 0; this.next = 0; this.now = { far: 0, down: false, left: 99, over: false, play: false }; }
  // from a tap or a key: browsers allow sound only then
  wake() {
    if (!this.ctx) {
      const A = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!A || !this.band) return;
      const c = this.ctx = new A({ latencyHint: "interactive" });
      this.tune = c.createGain(); this.snow = c.createBiquadFilter(); this.snow.type = "lowpass"; this.snow.frequency.value = 18000; this.snow.Q.value = 0.3;
      const soft = c.createDynamicsCompressor(); soft.threshold.value = -10; soft.ratio.value = 6; soft.attack.value = 0.003; soft.release.value = 0.12;
      this.out = c.createGain(); this.out.gain.value = 0.8; this.tune.gain.value = 0;
      this.tune.connect(this.snow); this.snow.connect(soft); soft.connect(this.out); this.out.connect(c.destination);
    }
    if (this.ctx.state !== "running") this.ctx.resume().catch(() => {});
  }
  prepare() { this.band?.prepare(); }
  sleep() { this.ctx?.suspend().catch(() => {}); }
  play(buffer, at, loud, pan = 0, to = this.tune, long = 0, rate = 1) {      // long: it fades out then
    const c = this.ctx, s = c.createBufferSource(), g = c.createGain();
    at = Math.max(at, c.currentTime);
    s.buffer = buffer; s.playbackRate.value = rate; g.gain.value = loud; s.connect(g);
    if (long) { g.gain.setValueAtTime(loud, at + long - 0.03); g.gain.linearRampToValueAtTime(0, at + long); }
    if (pan && c.createStereoPanner) { const p = c.createStereoPanner(); p.pan.value = pan; g.connect(p); p.connect(to); } else g.connect(to);
    s.start(at); if (long) s.stop(at + long + 0.02);
  }
  click(what) {                                  // "click": a letter; "lock": chosen; "done"
    if (!this.ctx || !this.on) return;
    const t = this.ctx.currentTime;
    if (what === "done") [72, 76, 79, 84].forEach((n, k) => this.play(this.band.get("marimba", n), t + 0.07 * k, 0.4, 0, this.out));
    else this.play(this.band.get(what, 0), t, 1, 0, this.out);
  }
  // every frame: how far down (0 to 1), lying in the snow, seconds on the clock, over, and whether there is a tune now
  tell(far, down, left, over, play) {
    this.now = { far: Math.min(Math.max(far, 0), 1), down, left, over };
    const c = this.ctx;
    if (!c || c.state !== "running") return;
    const t = c.currentTime;
    this.tune.gain.setTargetAtTime(play && this.on ? 0.62 : 0, t, 0.08);
    this.snow.frequency.setTargetAtTime(down ? 420 : 18000, t, 0.05);
    if (this.next < t - 0.5) this.next = t + 0.05;
    while (this.next < t + 0.16) this.next += this.bar(this.next);
  }
  bar(at0) {                                     // the next beat; returns how long it lasts
    const { far, down, left, over } = this.now, long = 60 / (SLOW + (FAST - SLOW) * far), six = long / 4, bar = this.beat >> 2 & 15, b = this.beat & 3, up = far > 0.75 ? 2 : 0;       // (a key change for the last stretch)
    ++this.beat;
    const play = (kind, at, midi, n, loud, pan = 0) => {
      const s = n * six, long = kind === "whistle" ? 0.9 * s + 0.05 : kind === "tuba" ? 0.8 * s + 0.06 : 0;
      this.play(this.band.get(kind, midi), at0 + (at - 4 * b) * six + (at % 2 ? 0.14 * six : 0), loud, pan, this.tune, long, kind === "slide" ? LONGEST.slide / s : 1);
    }, here = (at) => at >= 4 * b && at < 4 * b + 4;
    if (over) return long;
    const [root, chord] = CHORDS[bar];
    if (!down) {
      for (const [at, n, note] of TUNE[bar]) if (here(at)) {
        if (typeof note === "string") { play(note, at, 60 + up, n, note === "slide" ? 0.20 : 0.16); continue; }
        play("marimba", at, note + up, n, 0.34, -0.15);
        if (far > 0.12) play("whistle", at, note + up, n, 0.05 + 0.07 * far, 0.15);
        if (far > 0.55) play("marimba", at, note + up + 12, n, 0.10, 0.35);
      }
      for (const at of [2, 6, 10, 14]) if (here(at)) for (const k of chord) play("pluck", at, root + k + up, 2, 0.10, 0.3);
      if (far > 0.35) for (let at = 4 * b; at < 4 * b + 4; ++at) play("pluck", at, root + 12 + chord[(at * 2 + bar) % 3] + 12 * (at % 4 === 3) + up, 1, 0.045 + 0.04 * far, -0.4);       // (runs up and down, later on)
    }
    for (const [at, k] of BASS) if (here(at)) play("tuba", at, root - 24 + k % 12 + up, 2, 0.30);
    if (!down) {
      for (const at of [4 * b, 4 * b + 2]) play("bells", at, 0, 1, at % 4 === 0 ? 0.10 : 0.06, 0.2);
      if (far > 0.05 && b % 2 === 0) play("kick", 4 * b, 0, 1, 0.45);
      if (far > 0.18 && b % 2 === 1) play("clap", 4 * b, 0, 1, 0.20);
      if (far > 0.6) { play("kick", 4 * b, 0, 1, 0.25); play("bells", 4 * b + 1, 0, 1, 0.05); play("bells", 4 * b + 3, 0, 1, 0.05); }       // (four on the floor)
    }
    if (left < 6) for (let at = 4 * b; at < 4 * b + 4; at += left > 3 ? 2 : 1) play("tick", at, 0, 1, 0.30);
    return long;
  }
}

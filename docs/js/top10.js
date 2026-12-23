// The top 10 of each mode and the three letters you enter it with (top10.py): wheels that spin on after you let go and click
// past every letter. Kept in this browser, each row with its run: tap one to watch it.
export const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ";       // (one step back from A: the space)
const MOST = 10, mod = (a, n) => ((a % n) + n) % n;

export class Wheel {                             // at: which letter is in front, in letters (2.5: between C and D)
  static COAST = 0.32; static STEP = 0.055; static TOP = 16;       // [s] it takes to run out, after a spin, after a step; [letters/s] a held key's speed
  constructor(letter = "A") { this.at = this.goal = LETTERS.indexOf(letter); this.speed = 0; this.tau = Wheel.STEP; this.held = 0; this.since = 0; }
  press(way) { if (this.held === way) return; this.goal = Math.round(this.goal) + way; this.tau = Wheel.STEP; this.held = way; this.since = 0; }
  release() { if (this.held && this.since > 0.28) this.letGo(this.speed); this.held = 0; }
  letGo(speed) { this.goal = Math.round(this.at + speed * Wheel.COAST); this.tau = Wheel.COAST; this.speed = speed; }
  drag(letters) { this.at += letters; this.goal = this.at; this.held = 0; }
  turnTo(letter) { const n = LETTERS.length, at = Math.round(this.at), h = Math.floor(n / 2); this.goal = at + mod(LETTERS.indexOf(letter) - at + h, n) - h; this.tau = 0.09; this.held = 0; }
  step(dt) {                                     // how many letters clicked past
    const was = Math.round(this.at);
    if (this.held) this.since += dt;
    if (this.held && this.since > 0.28) {
      this.speed += (this.held * Wheel.TOP - this.speed) * (1 - Math.exp(-dt / 0.25));
      this.at += this.speed * dt; this.goal = this.at;
    } else {
      const d = this.at - this.goal, tau = Math.min(this.tau, 0.045 + 0.55 * Math.abs(d)), to = this.goal + d * Math.exp(-dt / tau);    // (the last half letter snaps into place)
      this.speed = (to - this.at) / dt;
      this.at = Math.abs(to - this.goal) < 0.01 ? this.goal : to;
    }
    return Math.abs(Math.round(this.at) - was);
  }
}

export class Initials {                          // the three wheels and the button after them (on: 0, 1, 2 or 3), by keys, mouse or finger
  static Y = 266; static GAP = 132; static HIGH = 84; static FLICK = 60; static BUTTON = [-110, 430, 110, 492];       // below the panel's top, from its middle
  constructor(name = "AAA") {
    this.wheels = [...(name + "   ").slice(0, 3)].map((c) => new Wheel(LETTERS.includes(c) ? c : " "));
    this.on = 0; this.done = false; this.finger = null; this.trail = []; this.seen = 0;
  }
  get name() { const s = this.wheels.map((w) => LETTERS[mod(Math.round(w.goal), LETTERS.length)]).join(""); return s.trim() ? s : "AAA"; }
  get still() { return this.finger === null && this.wheels.every((w) => w.at === w.goal && !w.held); }
  key(name, down) {
    const w = this.wheels[Math.min(this.on, 2)];
    if (name === "up" || name === "down") { if (!down) w.release(); else if (this.on < 3) w.press(name === "up" ? 1 : -1); return; }
    if (!down) return;
    w.release();
    if (name === "enter") this.done = true;
    else if (name === "left" || name === "back") this.on = Math.max(this.on - 1, 0);
    else if (name === "right") this.on = Math.min(this.on + 1, 3);
    else if (name.length === 1 && LETTERS.includes(name) && this.on < 3) { w.turnTo(name); ++this.on; }
  }
  touch(x, y, t, state) {                        // state: 1 down, 0 moved, -1 up; t in seconds
    const { Y, GAP, HIGH, FLICK, BUTTON: b } = Initials;
    if (state > 0) {
      const k = Math.round(x / GAP) + 1;
      if (x >= b[0] - 10 && x <= b[2] + 10 && y >= b[1] - 10 && y <= b[3] + 10) this.done = true;
      else if (k >= 0 && k <= 2 && y - Y > -100 && y - Y < HIGH + 70) {
        this.on = k; this.finger = this.start = y; this.trail = [[t, y]]; this.seen = Math.round(this.wheels[k].at); this.wheels[k].drag(0);
      }
    } else if (this.finger !== null) {
      const w = this.wheels[this.on];
      w.drag((this.finger - y) / FLICK);
      this.finger = y; this.trail = [...this.trail.filter((p) => t - p[0] < 0.10), [t, y]];
      if (state < 0) {
        const [t0, y0] = this.trail[0], [t1, y1] = this.trail[this.trail.length - 1];
        if (Math.abs(y - this.start) < 6 && !(y - Y >= 0 && y - Y <= HIGH)) { w.press(y < Y ? 1 : -1); w.release(); }             // (a tap on an arrow)
        else w.letGo(Math.max(-40, Math.min(40, (y0 - y1) / FLICK / Math.max(t1 - t0, 0.02))));
        this.finger = null;
      }
    }
  }
  step(dt) {
    let n = 0;
    this.wheels.forEach((w, k) => { if (this.finger === null || k !== this.on) n += w.step(dt); });
    if (this.finger !== null) { const now = Math.round(this.wheels[this.on].at); n += Math.abs(now - this.seen); this.seen = now; }
    return n;
  }
}

const KEY = "microduck_ski_top10", good = (r) => r && typeof r.name === "string" && Number.isInteger(r.score) && Number.isInteger(r.metres) && Number.isInteger(r.hill) && typeof r.finished === "boolean";
export class Top10 {                             // several tabs may have it open: every change starts from what is stored now
  constructor(first, store = null) {
    this.store = store; this.name = null; this.rows = structuredClone(first);
    this.read();
  }
  read() {
    try {
      const d = JSON.parse(this.store.getItem(KEY)), rows = {};
      for (const [mode, v] of Object.entries(d.rows)) rows[mode] = v.filter(good).sort((a, b) => b.score - a.score).slice(0, MOST);
      if (Object.keys(rows).length) { this.rows = rows; this.name = d.name; }
    } catch { /* nothing kept yet, or not here (private browsing): this visit only */ }
  }
  place(mode, score) { const k = 1 + (this.rows[mode] || []).filter((r) => r.score >= score).length; return k <= MOST && score > 0 ? k : null; }
  add(mode, row) {                               // its place, or null: too low
    this.read();
    const k = this.place(mode, row.score);
    if (k) { const rows = this.rows[mode] ||= []; rows.splice(k - 1, 0, row); rows.length = Math.min(rows.length, MOST); this.save(); }
    return k;
  }
  rename(mode, row, name) {
    this.read();
    const rows = this.rows[mode] || [], same = JSON.stringify(row), k = rows.findIndex((r) => JSON.stringify(r) === same);
    if (k >= 0) rows[k] = row;
    row.name = this.name = name;
    this.save();
  }
  save() { try { this.store.setItem(KEY, JSON.stringify({ name: this.name, rows: this.rows })); } catch { /* full or forbidden */ } }
}

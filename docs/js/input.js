// Keys and fingers. Both end in the same few words: down (held: left, right, jump, down) and pressed (once).
const CODES = { ArrowLeft: "left", ArrowRight: "right", ArrowUp: "up", ArrowDown: "down", Space: "jump", ShiftLeft: "boost", ShiftRight: "boost", Escape: "quit", Enter: "enter", NumpadEnter: "enter", Backspace: "back" };
const LETTER = { a: "left", d: "right", w: "up", s: "down", q: "q", e: "e", f: "throw", b: "boost", r: "restart", n: "new", c: "camera", m: "mode", t: "tune", v: "video", i: "initials" };
const START = 13, DRAG = 42, BRAKE = 38, SWIPE = 30;       // [css pixels] a thumb moves: until it steers, before the middle follows it, down to brake, a swipe

export class Input {
  // game: {down, pressed, entry, place(x, y): in the page's units, tap(x, y): a button was there, wheel(...)}
  constructor(canvas, game) {
    Object.assign(this, { canvas, game, thumbs: new Map(), touch: matchMedia("(pointer: coarse)").matches });
    addEventListener("keydown", (e) => { if (!e.metaKey && !e.ctrlKey && !e.altKey && this.key(e, 1)) e.preventDefault(); });
    addEventListener("keyup", (e) => this.key(e, 0));
    addEventListener("blur", () => { game.down.clear(); this.thumbs.clear(); });
    for (const [name, state] of [["pointerdown", 1], ["pointermove", 0], ["pointerup", -1], ["pointercancel", -1]]) canvas.addEventListener(name, (e) => { e.preventDefault(); this.pointer(e, state); });
    for (const name of ["touchstart", "touchmove", "touchend", "contextmenu", "gesturestart", "dblclick"]) canvas.addEventListener(name, (e) => e.preventDefault(), { passive: false });
  }
  key(e, state) {
    const { game } = this;
    if (state) this.touch = false;
    if (state) game.wake();
    if (game.entry) {
      const c = e.key.length === 1 ? e.key.toUpperCase() : "", name = e.code === "Escape" ? "enter" : CODES[e.code] && e.code !== "Space" && !e.code.startsWith("Shift") ? CODES[e.code] : /^[A-Z0-9 ]$/.test(c) ? c : null;
      if (!name) return false;
      if (!e.repeat) game.letter(name, state);
      return true;
    }
    const name = CODES[e.code] || LETTER[e.key.toLowerCase()];
    if (!name) return false;
    if (state) { if (!game.down.has(name)) game.pressed.push(name); game.down.add(name); } else game.down.delete(name);
    return true;
  }
  pointer(e, state) {
    const { game, thumbs } = this, t = e.timeStamp / 1000, [x, y] = game.place(e.clientX, e.clientY);
    if (state > 0) { this.touch = e.pointerType !== "mouse"; game.wake(); try { this.canvas.setPointerCapture(e.pointerId); } catch { /* gone already */ } }
    if (game.entry) { if (state || e.buttons) game.wheel(x, y, t, state); return; }
    if (state > 0) {
      if (game.tap(x, y)) return;
      if (!this.touch) return;
      const side = e.clientX < innerWidth / 2 ? "steer" : "jump";
      thumbs.set(e.pointerId, { side, x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, trail: [[t, e.clientX, e.clientY]], swiped: false });
      if (side === "jump") game.down.add("jump");
      return;
    }
    const q = thumbs.get(e.pointerId);
    if (!q) return;
    q.x = e.clientX; q.y = e.clientY;
    if (q.side === "steer") {
      const dx = q.x - q.x0, dy = q.y - q.y0;
      if (Math.abs(dx) > DRAG) q.x0 = q.x - Math.sign(dx) * DRAG;                     // (so that turning back is quick)
      if (dy < -10) q.y0 = q.y + 10;
      this.set("left", state === 0 && dx < -START); this.set("right", state === 0 && dx > START); this.set("down", state === 0 && dy > BRAKE);
    } else {
      q.trail = [...q.trail.filter((p) => t - p[0] < 0.18), [t, q.x, q.y]];
      const dx = q.x - q.trail[0][1], dy = q.y - q.trail[0][2];
      if (!q.swiped && Math.hypot(dx, dy) > SWIPE && (game.air || state < 0)) { q.swiped = true; game.swipe(Math.abs(dx) > Math.abs(dy) ? dx < 0 ? "q" : "e" : dy < 0 ? "up" : "down"); }
      if (state < 0) game.down.delete("jump");
    }
    if (state < 0) thumbs.delete(e.pointerId);
  }
  set(name, on) { if (on) this.game.down.add(name); else this.game.down.delete(name); }
}

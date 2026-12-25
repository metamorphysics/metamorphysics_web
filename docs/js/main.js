// The game (game.py): the demo until somebody plays, runs against the clock, the top 10 with its letters, watching and saving
// a run. The simulation goes on in steps of 20 ms, whatever the screen does.
import { Ski } from "./core.js";
import { MODES } from "./rules.js";
import { Run } from "./run.js";
import { Pilot } from "./pilot.js";
import { decode, encode } from "./replay.js";
import { Scene } from "./scene.js";
import { CYAN, DIM, Page, RED, WHITE, YELLOW } from "./retro.js";
import * as hud from "./hud.js";
import { Initials, Top10 } from "./top10.js";
import { Sound } from "./music.js";
import { Input } from "./input.js";
import { Recorder, give, kind } from "./video.js";
import { Everyone } from "./board.js";

const TRICKS = { q: 1, e: 2, up: 3, down: 4, boost: 5, throw: 6 }, PLAY = ["left", "right", "jump", "enter", ...Object.keys(TRICKS)], IDLE = 25;
const options = new URLSearchParams(location.search), $ = (id) => document.getElementById(id);

class Game {
  constructor(ski, scene, first, build) {
    Object.assign(this, { ski, scene, build, down: new Set(), pressed: [], page: new Page(), sound: new Sound(), entry: null, row: null, buttons: [], view: 0, attempt: 0, best: 0 });
    this.first = first; this.everyone = null; this.picked = this.passing = "week"; this.turn = -1; this.held = 0; this.shown = false;     // (the table of all players; the one you see: week, ever or mine)
    this.home = this.seed = +(options.get("seed") ?? 5); this.stage = +(options.get("stage") ?? 1); this.mode = MODES[0];
    this.demo = true; this.film = null; this.asked = null;
    let store = null; try { store = localStorage; } catch { /* forbidden: this visit only */ }
    this.top = new Top10(first, store); this.saved = store;
    this.visitor = "";
    try {
      this.visitor = store.getItem("microduck_ski_vid") || "";
      if (!this.visitor) { this.visitor = Math.random().toString(36).slice(2, 10); store.setItem("microduck_ski_vid", this.visitor); }
    } catch { this.visitor = Math.random().toString(36).slice(2, 10); }
    try { this.sound.on = store.getItem("microduck_ski_tune") !== "off"; } catch { /* on */ }
    this.canvas = scene.gl.canvas; this.insets = [0, 0, 0, 0];
    this.input = new Input(this.canvas, this);
    $("paper").onclick = () => $("paper").blur(); $("paper").onkeydown = (e) => e.stopPropagation();       // (Enter on the link opens it, afterwards it plays again)
    this.sharp = Math.min(devicePixelRatio || 1, 2); this.pace = { n: 0, sum: 0, was: null, stop: false };
    this.hillNow = null;
    this.start();
  }

  // ---- the table of all players ------------------------------------------------------------------------------------------------
  async join() {
    const all = await Everyone.find();
    if (!all) return;
    all.lookupIp();
    try { if (!await all.load(this.build)) return; } catch (e) { console.warn("no shared table: " + e.message); return; }
    this.everyone = all;
    if (!options.has("seed")) { this.home = all.seed; if (this.demo) { this.seed = this.home; this.start(); } }        // (this week's hill)
  }
  logPlay(outcome) {                             // log every human game (even without highscore) to the sheet's "plays" tab
    const { everyone: all, run } = this;
    if (!all || !run || run._logged || this.demo || this.watching) return;
    if (options.has("pilot") && !all.url.startsWith("http://localhost")) return;
    run._logged = true;
    const r = run.rules;
    const place = all.counts(run) ? all.table(run.mode, this.first).filter((q) => q.score >= r.score).length + 1 : 99;
    const device = (this.input?.touch || (navigator.maxTouchPoints > 0 && Math.min(innerWidth, innerHeight) < 900)) ? "mobile" : "desktop";
    all.logPlay({
      build: this.build,
      visitor: this.visitor,
      name: this.top.name || "",
      score: r.score,
      metres: r.far,
      finished: r.madeIt,
      outcome,
      mode: run.mode,
      stage: run.stage,
      seed: run.seed,
      time: Math.round(run.steps * 0.02 * 10) / 10,
      device,
      highscore: place <= 10 && r.score > 0
    });
  }
  get which() { return this.demo ? this.passing : this.picked; }
  get tabs() { return !this.everyone ? [] : [["THIS WEEK", "week"], ...(this.everyone.ever ? [["ALL TIME", "ever"]] : []), ["MINE", "mine"]]; }
  table(mode) { return this.everyone && this.which !== "mine" ? this.everyone.table(mode, this.first, this.which) : this.top.rows[mode] || []; }
  async send() {                                 // the last run, once: with the letters it has now
    const { everyone: all, run } = this, last = this.lastRun;
    if (!all || !last || last.sent || !all.counts(run)) return;
    if (options.has("pilot") && !all.url.startsWith("http://localhost")) return;                     // (the computer's own runs: only for tests)
    last.sent = true;
    const say = (s, seconds = 8) => { if (this.run === run) { this.note = s; this.noteUntil = this.t + seconds; } };
    const place = all.table(run.mode, this.first).filter((r) => r.score >= run.rules.score).length + 1;
    if (place > 10 || !run.rules.score) return;
    say("SENDING YOUR RUN ...", 60);
    try {
      const r = await all.send(run, last.name, this.build, last.keys);
      if (r.ok && r.place) { last.id = r.id; await all.load(this.build); const at = (which) => 1 + all.table(run.mode, this.first, which).findIndex((q) => q.id === r.id), week = at("week"), ever = all.ever ? at("ever") : 0; say(!week ? "SENT!" : `NUMBER ${week} THIS WEEK` + (ever ? `, ${ever} OF ALL TIME!` : "!")); }
      else say(r.ok ? "SENT!" : "NOT IN THE TABLE: " + r.why.toUpperCase());
    } catch { say("THE SHARED TABLE DOES NOT ANSWER"); }
  }

  // ---- a run ----------------------------------------------------------------------------------------------------------------
  start(watch = null) {
    this.watching = watch;                       // a row of the top 10, or the last run: {name, seed, hill, mode, keys}
    const seed = watch ? watch.seed : this.seed, stage = watch ? watch.hill : this.stage, mode = watch ? watch.mode : this.demo ? MODES[0] : this.mode;
    this.run = new Run(this.ski, { seed, stage, mode, keys: watch && decode(watch.keys) });
    if (this.hillNow !== seed + "/" + stage) { this.hillNow = seed + "/" + stage; this.scene.newHill(this.run.hill); }
    else { this.scene.hill = this.run.hill; this.scene.clear(); }
    if (!this.demo && !watch) ++this.attempt;
    this.now = this.ski.links.slice(); this.before = this.now.slice(); this.mid = this.now.slice();
    this.pack = this.ski.pack.slice();
    this.say(stage === 1 ? "Go!" : `Hill ${stage}.  Go!`, 1.5);
    Object.assign(this, { added: "", addedUntil: 0, entry: null, row: null, finished: null, speed: 0, x: 0, note: "", noteUntil: 0, wish: null });
    this.pilot = this.demo || options.has("pilot") ? new Pilot(this.ski, this.run.hill) : null;
  }
  get t() { return this.run.t; }
  get air() { return this.run.air; }
  say(text, seconds = 1.6) { this.message = text; this.messageUntil = (this.run?.t ?? 0) + seconds; }
  step() {
    const { run, ski, scene } = this;
    let want = [0, 0, 0, 0];
    if (this.finished === null && !this.watching) {
      if (this.pilot) want = this.pilot.keys(run.t);
      else {
        let trick = 0;
        for (const k of this.pressed) if (k !== "down" || run.air) trick = TRICKS[k] ?? trick;
        if (!trick && this.wish && run.air) { trick = TRICKS[this.wish[0]]; this.wish = null; }                // (a swipe that also let go: once it flies)
        if (this.wish && run.t > this.wish[1]) this.wish = null;
        want = [this.down.has("left") - this.down.has("right"), +this.down.has("jump"), trick, +(this.down.has("down") && !run.air)];
      }
    }
    this.pressed = this.pressed.filter((k) => !(k in TRICKS) && k !== "left" && k !== "right" && k !== "jump");
    const say = run.step(want);
    [this.before, this.now] = [this.now, this.before]; this.now.set(ski.links);
    if (Math.max(...[0, 1, 2].map((c) => Math.abs(this.now[c] - this.before[c]))) > 0.4) this.before.set(this.now);         // (put back on its skis)
    this.speed = Math.hypot(ski.state[25], ski.state[26]); this.x = ski.state[4];
    scene.ride(this.now, ski.turn[0], ski.phase[0]);
    this.vanish();
    if (say) this.say(...say);
    if (run.rules.added) { this.added = run.rules.added; this.addedUntil = run.t + 1.3; }
    if (run.rules.over && this.finished === null) this.end();
  }
  vanish() {                                     // bunnies that are gone since the last step, in a puff of snow
    const now = this.ski.pack, was = this.pack, { hill } = this.run;
    for (const w of [3, 4]) for (let n = now[w] & ~was[w], b = 0; n; n >>>= 1, ++b) if (n & 1) {
      const k = 32 * (w - 3) + b, q = hill.bunny(k >> 1, k & 1, this.t);
      if (q) this.scene.puff([q[0], q[1], hill.height(q[0], q[1]) + 0.1], [0, 0, 0.5], 160, 0.8, 0.05);
    }
    was.set(now);
  }
  end() {
    const { run } = this, r = run.rules;
    this.finished = run.t;
    if (r.madeIt && !this.demo) this.sound.click("done");
    if (this.demo || this.watching) return;
    this.best = Math.max(this.best, r.score);
    this.logPlay(r.madeIt ? "finished" : "over");
    this.lastRun = { name: this.top.name || "AAA", seed: run.seed, hill: run.stage, mode: run.mode, keys: encode(run.keys), score: r.score };
    this.row = { ...this.lastRun, metres: r.far, finished: r.madeIt, day: new Date().toISOString().slice(0, 10), build: this.build };
    if (!this.top.add(this.mode, this.row)) this.row = null;                      // (at once, with your last letters)
    else if (this.top.name === null || this.mode !== "one fall") { this.entry = new Initials(this.row.name); return; }
    if (this.top.name !== null) this.send();
  }
  calm() { return this.run.rules.madeIt ? 2.6 : this.mode === "one fall" ? 0.9 : 1.5; }
  entered() {
    this.top.rename(this.mode, this.row, this.entry.name); this.lastRun.name = this.row.name;
    this.entry = null; this.down.clear(); this.pressed = [];
    this.send();
  }

  // ---- what you ask for -----------------------------------------------------------------------------------------------------------
  wake() { this.sound.wake(); }
  letter(name, state) {
    this.down.clear();
    if (this.t <= this.finished + this.calm()) return;                              // (not what you still held from skiing)
    this.entry.key(name, state);
    if (state && ["left", "right", "enter"].includes(name)) this.sound.click(name === "enter" ? "done" : "lock");
  }
  wheel(x, y, t, state) {
    if (this.t <= this.finished + this.calm()) return;
    this.entry.touch(x - this.page.wide / 2, y - this.panelTop, t, state);
    if (this.entry.done) this.sound.click("done");
  }
  swipe(what) { if (this.air) this.pressed.push(what); else this.wish = [what, this.t + 0.6]; }
  tap(x, y) {                                    // true if a button was there
    for (const [k, b] of this.buttons) if (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]) { this.pressed.push(k); return true; }
    if (this.demo || (this.watching && !this.film)) { this.pressed.push(this.demo ? "enter" : "quit"); return true; }
    return false;
  }
  commands() {
    if (this.film) { this.pressed = []; return; }
    if (this.entry) {
      this.pressed = [];
      if (!this.entry.done && this.t < this.finished + 90) {
        if (this.entry.still && this.entry.name !== this.row.name) this.top.rename(this.mode, this.row, this.entry.name);        // (kept as you turn them)
        return;
      }
      this.entered();
    }
    const has = (k) => this.pressed.includes(k);
    if (this.watching) {                         // a run you look at: anything ends it
      if (this.pressed.some((k) => k !== "tune" && k !== "camera") || (this.finished !== null && this.t > this.finished + 4)) { this.pressed = []; this.demo = true; this.start(); return; }
    } else {
      if (has("mode")) { this.mode = MODES[this.demo || this.mode === MODES[0] ? 1 : 0]; this.attempt = 0; }
      if (has("regular")) { this.mode = MODES[0]; this.attempt = 0; }
      const out = this.mode === "one fall" && this.finished !== null && !this.run.rules.madeIt && !this.demo, again = this.demo || (out && this.t > this.finished + 0.5);
      if (has("mode") || has("regular") || (again && this.pressed.some((k) => PLAY.includes(k) || k === "restart"))) {
        if (this.demo) { this.seed = this.home; this.stage = +(options.get("stage") ?? 1); }                   // (always the same hill to begin with)
        this.demo = false; this.pressed = this.pressed.filter((k) => k === "camera"); this.start();           // your turn, on this hill, from the top
      }
      if (this.finished !== null && this.t > this.finished + (this.demo ? 4 : IDLE)) { this.demo = true; this.pressed.push("new"); }
    }
    const left = [];
    for (const k of this.pressed) {
      if (k.startsWith("watch")) { const r = this.table(this.board)[+k.slice(5)]; if (r?.id) { this.fetch(r.id); break; } if (r?.keys) { this.demo = false; left.length = 0; this.start(r); break; } }
      else if (k === "video") { this.record(); break; }
      else if (k === "initials") { if (this.row && this.finished !== null) this.entry = new Initials(this.row.name); }
      else if (k === "tune") { this.sound.on = !this.sound.on; try { this.saved.setItem("microduck_ski_tune", this.sound.on ? "on" : "off"); } catch { /* this visit only */ } }
      else if (["week", "ever", "mine"].includes(k)) { if (this.demo) { this.passing = k; this.held = performance.now() + 15000; } else this.picked = k; }          // (in the demo: that table stays for a while)
      else if (k === "restart") { if (this.finished === null && this.run.steps >= 150) this.logPlay("retry"); this.start(); }
      else if (k === "camera") this.view = (this.view + 1) % 3;
      else if (k === "quit") { if (!this.demo) { if (this.finished === null && this.run.steps >= 150) this.logPlay("retry"); this.demo = true; this.start(); } }
      else if (k === "new") { if (this.finished === null && this.run.steps >= 150) this.logPlay("retry"); this.stage = this.demo ? 1 : this.stage + this.run.rules.madeIt; ++this.seed; this.attempt = 0; this.start(); }
      else if (k !== "enter" && k !== "back") left.push(k);
    }
    this.pressed = left;
  }

  async fetch(id) {                              // somebody's run, to watch it
    const { run } = this;
    try {
      const r = await this.everyone.run(id);
      if (this.run !== run || !r.ok || r.build !== this.build) return;                    // (skied on meanwhile)
      this.demo = false; this.entry = null; this.start(r);
    } catch { this.note = "THE SHARED TABLE DOES NOT ANSWER"; this.noteUntil = this.t + 5; }
  }

  // ---- a video: the last run once more, with a picture of its own size, while it is recorded ---------------------------------------
  record() {
    if (!this.lastRun) return;
    if (!kind()) { this.note = "NO VIDEO: THIS BROWSER CANNOT RECORD"; this.noteUntil = this.t + 6; return; }
    this.wake();
    const back = { run: this.run, row: this.row, demo: this.demo };
    this.film = { back, portrait: innerHeight > innerWidth }; this.demo = false; this.resize();
    this.start(this.lastRun);
    this.sound.beat = 0; this.sound.next = 0;
    try { this.film.recorder = new Recorder(this.canvas, this.sound); } catch (e) { this.filmed(null, String(e.message || e)); return; }
    $("film").hidden = false; $("film-say").textContent = "SAVING YOUR RUN AS A VIDEO. KEEP THIS PAGE OPEN."; $("film-give").hidden = true;
    $("film-end").textContent = "STOP"; $("film-end").onclick = () => this.filmed(null, "STOPPED");
  }
  async filmed(ok, why = "") {
    const { recorder } = this.film, f = this.film, s = this.lastRun.score;
    if (f.ending) return;
    f.ending = true;
    const blob = recorder ? await recorder.stop() : null;
    this.film = null; this.resize();
    this.demo = true; this.start(); this.lastFilm = blob;
    if (!ok || !blob?.size) { $("film").hidden = true; this.say(why || "NO VIDEO", 3); return; }
    const name = `microduck_ski_${s}.${blob.type.includes("mp4") ? "mp4" : "webm"}`;
    $("film").hidden = false; $("film-say").textContent = `YOUR VIDEO IS READY (${(blob.size / 1e6).toFixed(0)} MB)`; $("film-give").hidden = false; $("film-end").textContent = "CLOSE";
    $("film-give").onclick = async () => { const r = await give(blob, name); $("film-say").textContent = r === "saved" ? "SAVED IN YOUR DOWNLOADS" : r === "shared" ? "DONE!" : "YOUR VIDEO IS READY"; };
    $("film-end").onclick = () => { $("film").hidden = true; };
  }

  // ---- the picture ---------------------------------------------------------------------------------------------------------------------
  resize() {
    const c = this.canvas, w = innerWidth, h = innerHeight;
    const [a, b] = this.film ? this.film.portrait ? [720, 1280] : [1280, 720] : [Math.round(w * this.sharp), Math.round(h * this.sharp)];
    if (c.width !== a || c.height !== b) { c.width = a; c.height = b; }
    const s = getComputedStyle(document.documentElement);
    this.insets = this.film ? [0, 0, 0, 0] : ["--t", "--r", "--b", "--l"].map((k) => parseFloat(s.getPropertyValue(k)) || 0);
  }
  link(b) {                                      // the paper: a real link over its line in the table (a page that the game opens itself would be blocked)
    const a = $("paper"), k = innerWidth / this.page.wide, now = b ? b.map((v) => Math.round(v * k)) : [];
    if (now.join() === this.linked) return;
    this.linked = now.join(); a.hidden = !b;
    if (b) Object.assign(a.style, { left: now[0] + "px", top: now[1] + "px", width: now[2] - now[0] + "px", height: now[3] - now[1] + "px" });
  }
  place(x, y) { const r = this.canvas.getBoundingClientRect(); return [(x - r.left) / r.width * this.page.wide, (y - r.top) / r.height * this.page.high]; }
  paint() {
    const { page, run, t, shown } = this, r = run.rules, aspect = this.canvas.width / this.canvas.height, touch = this.input.touch;
    const wide = aspect >= 1.25 ? 720 * aspect : Math.max(540, 900 * Math.min(aspect, 1)), unit = this.film ? 0 : wide / innerWidth;
    page.clear(wide, wide / aspect);
    [page.top, page.right, page.bottom, page.left] = this.insets.map((q) => q * unit);
    const x = wide / 2, low = page.high - page.bottom, seconds = performance.now() / 1000;
    this.buttons = []; this.shown = false;
    const right = this.pack[1] ? [["BOOST!", WHITE]] : this.pack[0] ? [[(page.narrow ? "" : "PRESENT ") + "*".repeat(this.pack[0]), RED]] : [];
    if (run.stage > 1) right.push([`HILL ${run.stage}`, CYAN]);
    if (this.demo) right.push(["DEMO", CYAN]); else if (this.watching) right.push([this.watching.name, CYAN]); else if (this.mode === "one fall") right.push([page.narrow ? `TRY ${this.attempt}` : `ONE FALL, TRY ${this.attempt}`, CYAN]);
    const under = hud.bar(page, r.score, r.far, 3.6 * this.speed, this.finished !== null ? null : r.left * 0.02, right);
    const said = Math.max(under + 90, page.high * 0.2), total = `${r.far}M + ${r.points} POINTS = ${r.score}`, top = this.panelTop = page.narrow ? Math.max(under + 20, (page.high - 700) / 2) : Math.max(60, under + 8);
    if (t < this.addedUntil && this.finished === null) hud.said(page, this.added, x, under + 14, 2, CYAN);
    const board = this.finished !== null && !this.demo && !this.watching && t > this.finished + this.calm();
    if (board && this.entry) {
      hud.panel(page, top, top + 510);
      hud.title(page, this.message, x, top + 22, 5, t);
      page.middle(total, x, top + 78, page.narrow ? 2 : 3, WHITE);
      page.middle(`NUMBER ${1 + this.top.rows[this.mode].indexOf(this.row)} IN THE TOP 10!`, x, top + 122, page.narrow ? 2.5 : 3, YELLOW);
      hud.letters(page, this.entry, t, top);
      if (!touch) hud.said(page, "UP / DOWN: SPIN   LEFT / RIGHT: NEXT LETTER   SPACE: NONE   ENTER: DONE", x, top + 536, 2, CYAN);
      else hud.said(page, "FLICK THE LETTERS UP OR DOWN", x, top + 536, 2, CYAN);
    } else if (board) {
      this.board = this.mode;
      this.buttons = hud.top10(page, this.mode, this.table(this.mode), t, this.build, this.everyone && this.which !== "mine" ? this.lastRun : this.row, top, this.tabs, this.which);
      const k = (key, s) => touch ? s : `${key}: ${s}`;
      this.buttons.push(...hud.buttons(page, top + 512, [[k("R", "RETRY"), "restart"], [k("V", "SAVE VIDEO"), "video"], [r.madeIt ? k("N", "HARDER HILL!") : k("N", "OTHER HILL"), "new"], ...(this.row ? [[k("I", "LETTERS"), "initials"]] : [])], touch));
      hud.said(page, t < this.noteUntil ? this.note : `${this.message}  ${total}`, x, page.narrow || low < top + 640 ? top - 26 : low - 34, 2, YELLOW);
    } else if (this.demo && (t % 20 < 9 || performance.now() < this.held) && this.finished === null) {                 // (the top 10s come and go while nobody plays)
      const show = this.everyone?.ever ? ["week", "ever"] : ["week"];
      if (!shown && performance.now() >= this.held) { ++this.turn; this.board = MODES[Math.floor(this.turn / show.length) % 2]; this.passing = show[this.turn % show.length]; }
      this.shown = true;
      this.buttons = hud.top10(page, this.board, this.table(this.board), t, this.build, null, top, this.tabs, this.which);
    } else if (this.finished !== null) { hud.said(page, this.message, x, said, 5, YELLOW); hud.said(page, total, x, said + 76, 3, WHITE); }
    else if (t < this.messageUntil) hud.said(page, this.message, x, said, 4, YELLOW);
    if (this.demo) {
      const y = Math.min(low - (touch ? 90 : 60), Math.max(top + 540, page.high * 0.80));
      if (seconds % 1.2 < 0.8) hud.said(page, touch ? "TAP TO SKI" : "PRESS SPACE OR AN ARROW TO SKI", x, y - 34, touch ? 4 : 3, WHITE);
      this.buttons.push(...hud.buttons(page, y + 14, [[touch ? "ONE FALL MODE" : "M: ONE FALL AND YOU'RE OUT", "mode"], [`${touch ? "" : "T: "}MUSIC ${this.sound.on ? "ON" : "OFF"}`, "tune"]], false));
    } else if (this.film) { if (this.finished !== null) hud.CREDIT.forEach((s, k) => hud.said(page, s, x, low - 58 + 28 * k, 1.5, CYAN)); }
    else if (this.watching) hud.said(page, touch ? "TAP TO GO BACK" : "ANY KEY: BACK", x, low - 40, 2, CYAN);
    else if (this.finished === null) this.hints(page, touch, low, x, t, under);
    const paper = this.buttons.findIndex((b) => b[0] === "paper");                    // (at the bottom of the table)
    this.link(paper < 0 ? null : this.buttons.splice(paper, 1)[0][1]);
  }
  hints(page, touch, low, x, t, under) {
    if (touch) {                                 // two buttons for the right thumb, and where the left one is
      const a = 118, x1 = page.wide - page.right - 14, y1 = page.narrow ? low - 230 : low - 170, full = this.pack[0] > 0 && !this.pack[1];
      hud.button(page, "THROW", x1 - a, y1 - a, x1, y1, true, 2); this.buttons.push(["throw", [x1 - a - 6, y1 - a - 6, page.wide, y1 + 6]]);
      hud.button(page, "BOOST", x1 - a, y1 - 2 * a - 14, x1, y1 - a - 14, full && t * 3 % 1 < 0.7, 2); this.buttons.push(["boost", [x1 - a - 6, y1 - 2 * a - 20, page.wide, y1 - a - 8]]);
      hud.button(page, "AGAIN", page.left + 14, under + 12, page.left + 14 + 104, under + 62, false, 2); this.buttons.push(["restart", [0, under, page.left + 130, under + 74]]);
      const unit = page.wide / innerWidth;
      for (const q of this.input.thumbs.values()) if (q.side === "steer") {
        const [a0, b0] = [q.x0 * unit, q.y0 * unit], [a1, b1] = [a0 + Math.max(-42, Math.min(42, q.x - q.x0)) * unit, b0 + Math.max(-10, Math.min(48, q.y - q.y0)) * unit];
        page.frame(a0 - 62, b0 - 26, a0 + 62, b0 + 26, 4, DIM); page.box(a1 - 20, b1 - 20, a1 + 20, b1 + 20, this.down.has("down") ? RED : CYAN, 0.8);
      }
    }
    if (t < 9 && this.attempt < 4) {
      const lines = touch ? ["SKI BETWEEN THE FLAGS FOR TIME", "LEFT THUMB: DRAG TO STEER,", "PULL DOWN TO BRAKE", "RIGHT THUMB: HOLD, LET GO: JUMP", "IN THE AIR: SWIPE = FLIP / SPIN"]
        : ["SKI BETWEEN THE FLAGS: EVERY GATE ADDS TIME", "ARROWS: CARVE   DOWN: BRAKE   SPACE: HOLD, LET GO TO JUMP", "IN THE AIR: UP / DOWN FLIP, Q / E SPIN", "F: SNOWBALL   SHIFT: BOOST, WITH A PRESENT   R: RESTART"];
      const y = touch && page.narrow ? Math.max(under + 180, page.high * 0.3) : low - 28 * lines.length - 12;
      lines.forEach((s, k) => hud.said(page, s, x, y + 28 * k, 2, CYAN));
    }
  }
  draw(blend, dt) {
    const { ski, run, before: a, now: b, mid: L } = this;
    for (let k = 0; k < L.length; k += 7) {      // (between the last two steps: smooth at any rate)
      let dot = 0, n = 0;
      for (let c = 0; c < 3; ++c) L[k + c] = a[k + c] + blend * (b[k + c] - a[k + c]);
      for (let c = 3; c < 7; ++c) dot += a[k + c] * b[k + c];
      for (let c = 3; c < 7; ++c) { const q = a[k + c] + blend * ((dot < 0 ? -1 : 1) * b[k + c] - a[k + c]); L[k + c] = q; n += q * q; }
      n = 1 / Math.sqrt(n);
      for (let c = 3; c < 7; ++c) L[k + c] *= n;
    }
    const [side, distance, height] = [[0, 1.25, 0.36], [0.75, 1.0, 0.24], [Math.PI, 1.2, 0.22]][this.view], cam = this.scene.follow(L, ski.turn[0], ski.phase[0], dt, distance, side, height);
    this.paint();
    this.scene.draw({ links: L, cam, time: this.t + (blend - 1) * 0.02, pack: this.pack, ball: ski.ballTime[0] > 0 ? ski.ball.subarray(0, 3) : null, storm: Math.min(1, Math.max(0, this.x / run.hill.length)),
      cheer: this.finished !== null && run.rules.madeIt ? this.t - this.finished : null, page: this.page });
    this.scene.build(this.x, 14);
  }
  // fewer pixels if the phone cannot keep up. If that does not help, it was not the pixels (or it saves power at 30 a second)
  adapt(dt) {
    const p = this.pace;
    if (p.stop || this.film || dt > 0.1) return;
    p.sum += dt;
    if (++p.n < 60) return;
    const mean = p.sum / p.n; p.n = p.sum = 0;
    if (p.was !== null) { if (mean > 0.9 * p.was.mean) { this.sharp = p.was.sharp; p.stop = true; this.resize(); return; } p.was = null; }
    if (mean > 0.0195 && this.sharp > 0.8) { p.was = { mean, sharp: this.sharp }; this.sharp = Math.max(0.75, this.sharp * 0.75); this.resize(); }
  }
  loop() {
    let last = null, ahead = 0;
    this.stats = { frames: 0, cpu: 0, slow: 0, long: 0 };
    const frame = (time) => {
      requestAnimationFrame(frame);
      if (last === null) last = time;
      const passed = Math.min((time - last) / 1000, 0.1), t0 = performance.now(); last = time;
      this.commands();
      if (this.entry) { const n = this.entry.step(Math.max(passed, 0.001)); if (n) this.sound.click("click"); }
      ahead += passed;
      while (ahead >= 0.02) { this.step(); ahead -= 0.02; }
      this.draw(ahead / 0.02, passed);
      this.sound.tell(this.x / this.run.hill.length, this.ski.phase[0] !== 0, this.run.rules.left * 0.02, this.finished !== null, true);
      if (this.film?.recorder && this.finished !== null && this.t > this.finished + 5) this.filmed(true);
      this.adapt(passed);
      if (performance.now() - t0 < 6) this.sound.prepare();
      const s = this.stats, ms = performance.now() - t0; ++s.frames; s.cpu += ms; s.slow = Math.max(s.slow, ms); s.long += passed;
    };
    requestAnimationFrame(frame);
  }
}

async function begin() {
  const say = (s) => { $("say").textContent = s; };
  try {
    const get = async (f, how) => { const r = await fetch("data/" + f); if (!r.ok) throw new Error(`${f}: ${r.status}`); return r[how](); };
    const [wasm, policy, models, info, cpu] = await Promise.all([fetch("ski_core.wasm").then((r) => r.arrayBuffer()), get("policy.bin", "arrayBuffer"), get("models.bin", "arrayBuffer"), get("models.json", "json"), get("cpu.json", "json")]);
    const ski = await Ski.load(wasm, policy), canvas = $("view");
    const game = new Game(ski, new Scene(canvas, models, info), cpu.rows, cpu.build);
    globalThis.game = game;
    game.resize();
    addEventListener("resize", () => game.resize());
    document.addEventListener("visibilitychange", () => { if (document.hidden) { game.sound.sleep(); if (game.film?.recorder) game.filmed(null, "NO VIDEO: THE PAGE WAS HIDDEN"); } else if (game.sound.ctx) game.sound.wake(); });
    canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); say("THE PICTURE GOT LOST. RELOAD THE PAGE."); $("start").hidden = false; });
    $("start").hidden = true;
    game.loop();
    game.join();
  } catch (e) { console.error(e); say("THIS DID NOT WORK: " + (e.message || e)); }
}
begin();

// One run down one hill: the simulation, the rules and the keys, without any drawing. The page and Node play the same.
import { Rules } from "./rules.js";
import { LOGS, hillOf } from "./core.js";
import { pack, unpack } from "./replay.js";

export class Run {
  constructor(ski, { seed, stage = 1, mode = "regular", keys = null }) {
    Object.assign(this, { ski, seed, stage, mode, watch: keys });
    this.hill = ski.reset(hillOf(stage), seed);
    this.rules = new Rules(this.hill, mode);
    this.keys = [];
    this.logs = new Float32Array(LOGS.length);
    this.air = false;
    this.steps = 0;
    this.now = {};
    this.bits = new Int32Array(ski.state.buffer, ski.state.byteOffset, ski.state.length); this.sum = 0x811c9dc5 | 0;
    this.trail = [];                             // at every whole metre downhill: the step it got there, how far to the side [cm]
  }
  // a fingerprint of every state up to the end: another key somewhere, another fingerprint
  get print() { return (this.sum >>> 0).toString(16).padStart(8, "0"); }
  get t() { return this.steps * 0.02; }
  // [steer, jump, trick, brake] for the next 20 ms; what to say or null
  step(want, trip = 0) {
    let k = want;
    if (this.watch) k = unpack(this.keys.length < this.watch.length ? this.watch[this.keys.length] : 1);
    const { ski, bits } = this, over = this.rules.over;
    if (over) k = [0, 0, 0, 0]; else this.keys.push(pack(...k));
    ski.step(...k, trip);
    if (!over) for (let i = 0; i < bits.length; ++i) this.sum = Math.imul(this.sum ^ bits[i], 16777619);
    ++this.steps;
    if (!over && ski.state[4] >= this.trail.length / 2 + 1) this.trail.push(this.steps, Math.round(100 * ski.state[5]));
    this.air = !ski.contact[0] && !ski.contact[1];
    for (let i = 0; i < LOGS.length; ++i) { this.now[LOGS[i]] = ski.logs[i] - this.logs[i]; this.logs[i] = ski.logs[i]; }
    return this.rules.step(ski.state[4], ski.state[5], this.now);
  }
}

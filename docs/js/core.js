// The simulation (ski_core.wasm: ski.cu's own code, one duck, with its trained policy) and the hill, for the page and for Node.

export const LOGS = ["falls", "timeouts", "episodes", "steps", "heading", "speed", "air", "jumps", "pop", "landed", "airs", "reward",
  "height", "airtime", "spins", "spins_landed", "flips", "flips_landed", "rises", "risen", "rise_time", "down", "lean",
  "turning", "turn", "crashes", "stones", "bunnies", "gifts", "boosts", "thrown", "hits"];
export const LINKS = ["trunk_base", "yaw2roll", "hip_l", "upper_leg_left", "leg_left", "ankle_left", "ski_left", "cable_guide", "neck_pitch",
  "yaw_bearing_surface", "bottom_head_shell", "jaw", "yaw2roll_2", "hip_l_2", "upper_leg_right", "leg_right", "ankle_right", "ski_right"];
const HILL = { slope: 0.30, bump: 0.010, kick: 1.0, wind: 0.95, hard: 1.0 };
// after so many finishes: harder from the top on, and harder at its end than the one before
export const hillOf = (stage) => ({ ...HILL, hard: Math.min(1.0 + 0.25 * (stage - 1), 1.75) });

export class Ski {
  static async load(wasm, policy) {
    const { instance } = await WebAssembly.instantiate(wasm, {});
    return new Ski(instance.exports, new Float32Array(policy));
  }
  constructor(x, policy) {
    this.x = x;
    if (x._initialize) x._initialize();
    if (x.__wasm_call_ctors) x.__wasm_call_ctors();
    const m = x.memory.buffer, f = (p, n) => new Float32Array(m, p, n);
    f(x.web_policy(), policy.length).set(policy);
    this.state = f(x.web_state(), x.web_state_size());
    this.links = f(x.web_links(), 7 * LINKS.length);
    this.command = f(x.web_command(), 5);
    this.logs = f(x.web_logs(), LOGS.length);
    this.phase = new Int32Array(m, x.web_env(0), 1);
    this.turn = f(x.web_env(1), 1);
    this.contact = new Int32Array(m, x.web_env(2), 2);
    this.want = f(x.web_env(3), 1);
    this.pack = new Int32Array(m, x.web_env(4), 5);          // presents, boost, last present, bunnies gone (2 words)
    this.ball = f(x.web_env(5), 6);
    this.ballTime = new Int32Array(m, x.web_env(5) + 24, 1);
    this.io = f(x.web_io(), 1 << 16);
  }
  reset(par, seed) {
    this.x.web_reset(1, seed, par.slope, par.bump, par.kick, par.wind, par.hard);
    return new Hill(this, par, seed);
  }
  step(steer, jump, trick, brake, trip = 0) {
    const c = this.command;
    c[0] = steer; c[1] = jump; c[2] = trick; c[3] = trip; c[4] = brake;
    this.x.web_step();
  }
}

// As the simulation sees it: heights, the course, ramps, pines, gates, stones, bunnies, presents
export class Hill {
  constructor(ski, par, seed) {
    this.x = ski.x; this.io = ski.io; this.at = ski.x.web_io(); this.par = par; this.seed = seed;
    this.p5 = [par.slope, par.bump, par.kick, par.wind, par.hard];
    this.length = ski.x.ski_length();
  }
  ask(f, n, ...args) {                       // (io: 5 numbers of the hill, then the answer)
    this.io.set(this.p5, 0);
    const r = f(this.at, this.seed, ...args, this.at + 32);
    return r === 0 ? null : Array.from(this.io.subarray(8, 8 + n));
  }
  height(x, y) { return this.surface([x, y])[0]; }
  // of n places (x, y, x, y, ...): height and slopes, 3 numbers each. The view is only good until the next question
  surface(xy, ramps = 1) {
    const n = xy.length / 2, io = this.io;
    io.set(this.p5, 0);
    io.set(xy, 8);
    const out = 8 + 2 * n;
    this.x.web_heights(this.at, this.seed, n, this.at + 32, this.at + 4 * out, ramps);
    return io.subarray(out, out + 3 * n);
  }
  course(x) {                                // y of the middle line, its slope, its curvature (+ to the left)
    this.io.set(this.p5, 0);
    this.io[8] = x;
    this.x.ski_course(this.at, this.seed, 1, this.at + 32, this.at + 40);
    return [this.io[10], this.io[11], this.io[12]];
  }
  lane(x) {                                  // the free line's distance from it, + to the left
    this.io.set(this.p5, 0);
    this.io[8] = x;
    this.x.ski_lane(this.at, this.seed, 1, this.at + 32, this.at + 40);
    return this.io[10];
  }
  kicker(cell) { this.ask((...a) => { this.x.ski_kicker(...a); return 1; }, 5, cell); return Array.from(this.io.subarray(8, 13)); }   // x, y, cos, sin, height
  pine(i, side) { return this.ask(this.x.ski_pine, 3, i, side); }
  gate(i) { return this.ask(this.x.ski_gate, 5, i); }
  stone(i, j) { return this.ask(this.x.ski_stone, 3, i, j); }
  gift(i) { return this.ask(this.x.ski_gift, 2, i); }
  bunny(i, j, t) { return this.ask(this.x.ski_bunny, 4, i, j, t); }     // x, y, its hop's height, +1 looks left
}

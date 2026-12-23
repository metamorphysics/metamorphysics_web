// The computer player (play.py's Autopilot): follows the free line through the gates, takes the ramps, throws, boosts, brakes.
const clip = (x, a, b) => Math.min(b, Math.max(a, x));
const wrap = (a) => a - 2 * Math.PI * Math.floor(a / (2 * Math.PI) + 0.5);

export class Pilot {
  constructor(ski, hill, { tricks = [3, 1, 4, 2], sloppy = 0 } = {}) {
    Object.assign(this, { ski, hill, tricks, sloppy, count: -1, last: -1, threw: -99, ramps: new Map() });
  }
  ramp(cell) {
    if (!this.ramps.has(cell)) this.ramps.set(cell, this.hill.kicker(cell));
    return this.ramps.get(cell);
  }
  line(t, x, y, speed, course, ramp) {
    const { hill, sloppy } = this, { pack } = this.ski, v = Math.max(speed, 1.0);
    const c = Math.cos(course), xs = [], ys = [], head = [], bend = [];
    for (let k = 0; k < 19; ++k) {
      const q = x + c * 0.2 * k, [m, d1] = hill.course(q);
      xs.push(q); ys.push(m + hill.lane(q) * Math.sqrt(1 + d1 * d1));
    }
    for (let k = 0; k < 18; ++k) head.push(Math.atan2(ys[k + 1] - ys[k], xs[k + 1] - xs[k]));
    for (let k = 0; k < 15; ++k) bend.push((Math.abs(head[k + 1] - head[k]) + Math.abs(head[k + 2] - head[k + 1]) + Math.abs(head[k + 3] - head[k + 2])) / 3 / 0.2);
    const fast = Math.sqrt((sloppy ? 7.5 : 5.5) / Math.max(...bend.slice(0, 12), 0.12)), near = Math.max(...bend.slice(0, 8));
    const ahead = ramp === undefined ? Math.max(0.9, 0.40 + 0.40 * v) : clip(ramp + 1.6 + 0.75 * v, 1.2, 5.5);
    const xa = x + ahead * c, [ya, da] = hill.course(xa);
    let d = hill.lane(xa) + sloppy * (Math.sin(0.9 * t) + 0.6 * Math.sin(2.3 * t)), act = 0;
    const vx = Math.max(speed * c, 1.0), here = Math.trunc(x / 10);
    for (const cell of [here, here + 1]) for (const j of [0, 1]) {
      const k = 2 * cell + j, b = k >= 0 && k < 64 && !(pack[3 + (k >> 5)] >>> (k & 31) & 1) ? hill.bunny(cell, j, t) : null;
      if (!b || !(b[0] - x > 0.2 && b[0] - x < (sloppy ? 2.5 : 5.0))) continue;
      const late = hill.bunny(cell, j, t + (b[0] - x) / vx), [m, slope] = hill.course(b[0]);
      if (Math.abs((late[1] - m) / Math.sqrt(1 + slope * slope) - hill.lane(b[0])) < 0.42) {
        if (t - this.threw > 0.7) { act = 6; this.threw = t; }
        else if (b[0] - x < 2.5) d -= 0.45 * late[3];
      }
    }
    if (!act && pack[0] > 0 && pack[1] === 0 && near < 0.12 && speed < 3.6 && x < 0.6 * hill.length) act = 5;
    return [Math.atan2(ya + d * Math.sqrt(1 + da * da) - y, xa - x), act, ramp === undefined && v > fast + 0.15];
  }
  // steer (-1, 0, 1), jump held, trick or action, brake: as from keys
  keys(t) {
    const s = this.ski.state, x = s[4], y = s[5], vx = s[25], vy = s[26], course = Math.atan2(vy, vx), speed = Math.hypot(vx, vy);
    let cell = Math.floor(x / 10), along = -99, side = 0, k = null;
    for (const c of [cell, cell + 1]) {
      const q = this.ramp(c), a = (x - q[0]) * q[2] + (y - q[1]) * q[3];
      if (q[4] > 0 && a < 2.4) { k = q; cell = c; along = a; side = -(x - q[0]) * q[3] + (y - q[1]) * q[2]; break; }
    }
    let to, jump = 0, trick = 0, brake = false;
    if (along > -2.2 && Math.abs(side) < 1.2) {
      if (cell !== this.last) { this.last = cell; ++this.count; }
      const way = Math.atan2(k[3], k[2]);
      to = way - (along < 0 ? clip(1.3 * side / Math.max(-along, 0.8), -0.6, 0.6) : 0);
      if (Math.abs(side) < 0.7) to = way + clip(wrap(this.line(t, x, y, speed, course, -along)[0] - way), -0.30, 0.30);
      jump = along > -0.6 && along < 1.42 ? 1 : 0;
      trick = along > 1.5 && this.tricks.length ? this.tricks[this.count % this.tricks.length] : 0;
    } else [to, trick, brake] = this.line(t, x, y, speed, course);
    const d = wrap(to - this.ski.want[0]);
    return [Math.abs(d) > 0.10 ? Math.sign(d) : 0, jump, trick, brake ? 1 : 0];
  }
}

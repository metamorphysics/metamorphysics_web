// The game's rules (rules.py, line by line): the clock, the gates, the points. A replay's score is computed with them.
export const MODES = ["regular", "one fall"];
const START_TIME = 20.0, GATE_TIME = [4.0, 2.2];
const METRE = 10, SPIN = 300, FLIP = 500, BUNNY = 150, FINISH = 5000, SECOND_LEFT = 100, MOST_IN_A_ROW = 5;

export class Rules {
  constructor(hill, mode = "regular") {
    this.hill = hill; this.mode = mode;
    this.gates = [];
    for (let i = 0; i <= Math.floor(hill.length / 5); ++i) { const g = hill.gate(i); if (g) this.gates.push(g); }
    this.gate = this.combo = this.passed = 0;
    this.left = Math.round(50 * START_TIME);
    this.steps = this.points = this.falls = this.far = 0;
    this.over = this.madeIt = false;
    this.at = null;
    this.added = "";
  }
  get score() { return METRE * this.far + this.points; }

  // after a step: where the duck is and what happened (LOGS by name). Returns [what to say, for how long] or null
  step(x, y, now) {
    if (this.over) return null;
    const was = this.at || [x, y];
    this.at = [x, y];
    ++this.steps;
    let say = this.events(now);
    this.far = Math.max(this.far, Math.trunc(Math.min(x, this.hill.length)));
    this.through(was, x, y);
    --this.left;
    if (this.mode === "one fall" && this.falls) {
      this.over = true;
      say = ["Out!  " + Math.trunc(100 * this.far / this.hill.length) + "%", 1e9];
    } else if (x > this.hill.length || this.left <= 0) {
      this.over = true;
      this.madeIt = x > this.hill.length;
      if (this.madeIt) this.points += FINISH + SECOND_LEFT * Math.floor(this.left / 50);
      say = [this.madeIt ? "FINISH!!!" : "Time's up!", 1e9];
    }
    return say;
  }
  through(was, x, y) {
    this.added = "";
    while (this.gate < this.gates.length) {
      const [gx, gy, c, s, half] = this.gates[this.gate];
      const a = (was[0] - gx) * c + (was[1] - gy) * s, b = (x - gx) * c + (y - gy) * s;
      if (b < 0) return;
      const f = a < 0 ? a / (a - b) : 1.0;
      const side = -(was[0] + f * (x - was[0]) - gx) * s + (was[1] + f * (y - was[1]) - gy) * c;
      ++this.gate;
      if (Math.abs(side) <= half) {
        const more = Math.round(50 * (GATE_TIME[0] + (GATE_TIME[1] - GATE_TIME[0]) * gx / this.hill.length));
        ++this.combo; ++this.passed;
        const won = 100 * Math.min(this.combo, MOST_IN_A_ROW);
        this.left += more;
        this.points += won;
        this.added = "+" + (more * 0.02).toFixed(1) + " s   +" + won + (this.combo > 1 ? "   " + this.combo + " in a row" : "");
      } else { this.combo = 0; this.added = "missed the gate"; }
    }
  }
  events(n) {
    let say = null;
    if (n.boosts > 0) say = ["Whoosh!", 0.8];
    if (n.gifts > 0) say = ["A present!", 1.2];
    if (n.hits > 0) { this.points += BUNNY; say = ["Bunny gone!  +" + BUNNY, 1.0]; }
    if (n.episodes > 0) say = ["Back on the track!", 1.6];
    else if (n.falls > 0) {
      ++this.falls;
      say = [n.bunnies > 0 ? "Bunny!" : n.stones > 0 ? "Ouch, a stone!" : n.crashes > 0 ? "Into the pine!" : "Wipeout!", 1.6];
    } else if (n.risen > 0) say = ["Up again!", 0.8];
    else if (n.spins_landed > 0) { this.points += SPIN; say = ["Spin landed  +" + SPIN, 1.6]; }
    else if (n.flips_landed > 0) { this.points += FLIP; say = ["Flip landed  +" + FLIP, 1.6]; }
    else if (n.airs > 0 && n.airtime >= 0.4) {
      const won = Math.round(100 * n.airtime);
      this.points += won;
      say = ["Air " + n.airtime.toFixed(1) + " s  +" + won, 1.0];
    }
    return say;
  }
}

// What decides about a run that somebody sends in: it is played again, and only what comes out counts. The sender also says
// what came out there, the score and the run's fingerprint (run.js): if they differ, somebody changed the keys, or that
// computer does not calculate as this one. Then it is refused. The same file for the server, for Node and for the page.
//
// An upload: {v: 1, build, seed, stage, mode, keys, name, score, print}. Whatever else is in it is ignored.
import { MODES } from "./rules.js";
import { Run } from "./run.js";
import { alike, decode, encode } from "./replay.js";

export const NAME = /^[A-Z0-9 ]{3}$/;
const LONGEST = 50 * 60 * 6, LARGEST = 24000, SAME = 25;       // steps (6 minutes: no clock lasts that long), characters, metres (test/alike.mjs: honest runs 18 at most)

// a run that is (nearly) one of these? Says so, or null
export function copied(row, others) {
  if (others.some((o) => o.keys === row.keys)) return "this run is in the table already";
  const near = Math.max(0, ...others.map((o) => alike(o.trail, row.trail)));
  return near > SAME ? `${near} m of it are somebody else's run` : null;
}

// text: as it came in. ski: the simulation (core.js). now: {build, seeds: those that count today, others: [{keys, trail}] the hill's runs in the table}
// {ok: true, row} or {ok: false, why}
export function verify(ski, text, { build, seeds = null, others = [] }) {
  const no = (why) => ({ ok: false, why });
  if (typeof text !== "string" || text.length > LARGEST) return no("too long");
  let q, keys;
  try { q = JSON.parse(text); } catch { return no("not JSON"); }
  if (!q || typeof q !== "object" || q.v !== 1) return no("not a run");
  if (q.build !== build) return no("another version of the game");
  if (!Number.isInteger(q.seed) || q.seed < 0 || q.seed > 0xffffffff || (seeds && !seeds.includes(q.seed))) return no("not today's hill");
  if (!Number.isInteger(q.stage) || q.stage < 1 || q.stage > 9 || !MODES.includes(q.mode)) return no("no such hill or mode");
  if (typeof q.name !== "string" || !NAME.test(q.name) || !q.name.trim()) return no("three letters, digits or spaces");
  if (typeof q.keys !== "string") return no("no keys");
  try { keys = decode(q.keys, LONGEST); } catch { return no("not a replay"); }
  if (!keys.length || encode(keys) !== q.keys) return no("not a replay");      // (one way to write a run: a copy is a copy)
  if (others.some((o) => o.keys === q.keys)) return no(copied({ keys: q.keys }, others));
  const run = new Run(ski, { seed: q.seed, stage: q.stage, mode: q.mode, keys });
  while (!run.rules.over && run.steps < keys.length) run.step();
  if (!run.rules.over) return no("the run does not end");
  if (run.steps !== keys.length) return no("keys after the end");
  const r = run.rules;
  if (q.score !== r.score || q.print !== run.print) return no(`its keys give ${r.score} points, not what was sent`);
  const copy = copied({ keys: q.keys, trail: run.trail }, others);
  if (copy) return no(copy);
  return { ok: true, row: { name: q.name, score: r.score, metres: r.far, hill: q.stage, finished: r.madeIt, mode: q.mode, seed: q.seed, time: +(run.steps * 0.02).toFixed(2), keys: q.keys, trail: run.trail } };
}

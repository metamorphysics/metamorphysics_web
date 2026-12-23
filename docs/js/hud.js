// Everything on the screen that is not the hill (hud.py): the bar, messages, the top 10, the letters, the buttons. Landscape
// is 720 units high; upright is about 540 wide.
import { CYAN, DIM, NIGHT, RED, ROWS, WHITE, YELLOW } from "./retro.js";
import { Initials, LETTERS } from "./top10.js";
export const CREDIT = ["MICRODUCK SKI, MADE WITH METAMORPHYSICS.", "ROBOT: POLLEN ROBOTICS, CC BY-NC-SA 4.0"];

const fit = (page, s, size, margin = 24) => Math.min(size, (page.wide - page.left - page.right - margin) / (8 * s.length + 6));
export function said(page, s, x, y, size, color, alpha = 0.80) {           // on a dark plate: readable before snow, sky and pines
  size = fit(page, s, size);
  const w = 4 * size * s.length + 3 * size;
  page.box(x - w, y - 3 * size, x + w, y + 10 * size, NIGHT, alpha);
  page.middle(s, x, y, size, color);
}
export function bar(page, score, metres, speed, left, right) {             // returns where it ends
  const { wide: w, top: t, narrow } = page, x0 = page.left + 20, high = t + (narrow ? 78 : 48);
  page.box(0, 0, w, high, NIGHT, 0.85); page.box(0, high, w, high + 3, DIM);
  let x = page.text(String(score), x0, t + 13, 3, YELLOW);
  const far = `${metres}M  ${speed.toFixed(0)} KM/H`;
  if (narrow) page.text(far, x0, t + 50, 2, CYAN); else page.text(far, Math.max(x + 30, x0 + 180), t + 17, 2, CYAN);
  if (left !== null) page.middle(left.toFixed(1), w / 2, t + 10, 4, left < 6 && left * 4 % 1 < 0.7 ? RED : WHITE);
  x = w - page.right - 20;
  right.slice().reverse().forEach(([s, color], k) => {
    if (narrow) { page.text(s, x - 16 * s.length, t + 17 + 33 * k, 2, color); return; }
    x -= 16 * s.length; page.text(s, x, t + 17, 2, color); x -= 32;
  });
  return high + 3;
}
export function button(page, s, x0, y0, x1, y1, bright = true, size = 2) {
  page.box(x0, y0, x1, y1, NIGHT, 0.92); page.frame(x0, y0, x1, y1, 3, bright ? CYAN : DIM);
  page.middle(s, (x0 + x1) / 2, (y0 + y1) / 2 - 3.5 * size, size, bright ? CYAN : DIM);
}
// [[what it says, its key]] side by side, in as many rows as they need; returns [[key, place]] for mouse and finger
export function buttons(page, y, names, big) {
  const size = big ? 3 : 2, high = big ? 62 : 42, gap = big ? 16 : 24, wide = names.map(([s]) => 8 * size * s.length + (big ? 40 : 36)), room = page.wide - page.left - page.right - 16, rows = [[]], out = [];
  let x = 0;
  names.forEach((n, k) => { if (x && x + wide[k] > room) { rows.push([]); x = 0; } rows[rows.length - 1].push(k); x += wide[k] + gap; });
  for (const row of rows) {
    let at = (page.wide - row.reduce((a, k) => a + wide[k], gap * (row.length - 1))) / 2;
    for (const k of row) { button(page, names[k][0], at, y, at + wide[k], y + high, true, size); out.push([names[k][1], [at - gap / 2, y - 6, at + wide[k] + gap / 2, y + high + 6]]); at += wide[k] + gap; }
    y += high + 12;
  }
  return out;
}
export function panel(page, y0, y1) {
  const wide = Math.min(880, page.wide - page.left - page.right - 12), x = page.wide / 2;
  page.box(x - wide / 2, y0, x + wide / 2, y1, NIGHT, 0.96); page.frame(x - wide / 2, y0, x + wide / 2, y1, 4, DIM);
}
export function title(page, s, x, y, size, t) {                            // every letter in the next color, and the colors walk on
  size = fit(page, s, size, 60); x -= 4 * size * s.length;
  [...s].forEach((c, k) => page.text(c, x + 8 * size * k, y, size, ROWS[(((k - Math.floor(6 * t)) % 10) + 10) % 10]));
}
export function top10(page, mode, rows, t, build, mine = null, y = 84, tabs = [], which = "") {          // mine: your line, it blinks. tabs: [[what it says, its key]]. Returns the places to tap
  const { narrow } = page, x = page.wide / 2, left = narrow ? x - 250 : x - 396, out = [];
  panel(page, y, y + 500);
  if (tabs.length) {                           // whose: a tab for each table
    title(page, mode === "one fall" ? "ONE FALL TOP 10" : "TOP 10", x, y + 20, 6, t);
    const wide = narrow ? 160 : 200, gap = 10, x0 = x - (tabs.length * (wide + gap) - gap) / 2;
    tabs.forEach(([s, key], k) => {
      const a = x0 + k * (wide + gap), on = key === which;
      if (on) { page.box(a, y + 76, a + wide, y + 112, CYAN); page.middle(s, a + wide / 2, y + 87, 2, NIGHT); } else button(page, s, a, y + 76, a + wide, y + 112, false);
      out.push([key, [a - gap / 2, y + 66, a + wide + gap / 2, y + 118]]);
    });
  } else {
    title(page, "TOP 10", x, y + 26, 6, t);
    page.middle(mode === "one fall" ? "ONE FALL AND YOU'RE OUT" : "REGULAR", x, y + 86, 2, CYAN);
  }
  for (let k = 0; k < 10; ++k) {
    const r = rows[k], at = y + 126 + 36 * k;
    let color = ROWS[k];
    if (r && mine && (r === mine || (r.id && r.id === mine.id))) color = t * 3 % 1 < 0.6 ? WHITE : CYAN;
    page.text(String(k + 1).padStart(2), left, at, 3, color);
    if (!r) { page.text("...", left + (narrow ? 62 : 78), at, 3, DIM); continue; }
    page.text(r.name, left + (narrow ? 62 : 78), at, 3, color);
    page.text(String(r.score).padStart(7), left + (narrow ? 134 : 168), at, 3, color);
    page.text(String(r.metres).padStart(4) + "M", left + (narrow ? 316 : 358), at, 3, color);
    const more = (r.finished ? narrow ? "*" : "FINISH!" : "") + (r.hill > 1 ? narrow ? "H" + r.hill : "  HILL " + r.hill : "");
    page.text(more, left + (narrow ? 446 : 504), at + 4, 2, color);
    if (r.id || (r.keys && r.build === build)) { out.push(["watch" + k, [left - 20, at - 8, x + (narrow ? 250 : 396), at + 28]]); if (!narrow && more.length < 8) page.text("WATCH", left + 644, at + 4, 2, DIM); }
  }
  if (narrow && out.length > tabs.length) page.text("TAP A ROW TO WATCH THAT RUN", left, y + 480, 1.5, DIM);
  const [s, size] = narrow ? ["ARXIV PAPER", 1.5] : ["PAPER: ARXIV 2612.29337", 2], from = narrow ? x + 250 - 8 * size * s.length : x - 4 * size * s.length;
  page.text(s, from, y + (narrow ? 480 : 477), size, DIM);
  out.push(["paper", [from - 12, y + 472, from + 8 * size * s.length + 12, y + 506]]);
  return out;
}
export function letters(page, entry, t, top) {                             // as on wheels behind small windows
  const { Y, GAP, HIGH, BUTTON: b } = Initials, m = page.wide / 2, y = top + Y;
  entry.wheels.forEach((w, k) => {
    const x = m + (k - 1) * GAP, on = k === entry.on;
    for (const i of [Math.floor(w.at), Math.floor(w.at) + 1]) page.text(LETTERS[((i % LETTERS.length) + LETTERS.length) % LETTERS.length], x - 42, y + (i - w.at) * 108, 12, on ? CYAN : DIM, [y - 12, y + HIGH + 12]);
    if (on) { page.text("^", x - 17.5, y - 54, 5, CYAN); page.text("~", x - 17.5, y + HIGH + 22, 5, CYAN); } else page.box(x - 57, y + HIGH + 22, x + 57, y + HIGH + 31, DIM);
  });
  button(page, "SUBMIT", m + b[0], top + b[1], m + b[2], top + b[3], entry.on === 3 || t * 2 % 1 < 0.7, 3);
}

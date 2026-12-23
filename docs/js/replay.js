// A run as a short text (replay.py): one byte a step, run lengths, base64
export const pack = (steer, jump, trick, brake) => (steer + 1) | (jump ? 4 : 0) | trick << 3 | (brake ? 64 : 0);
export const unpack = (b) => [(b & 3) - 1, b >> 2 & 1, b >> 3 & 7, b >> 6 & 1];

export function encode(keys) {
  let out = "";
  for (let i = 0; i < keys.length;) {
    let j = i;
    while (j < keys.length && keys[j] === keys[i]) ++j;
    out += String.fromCharCode(keys[i]);
    let n = j - i;
    for (; n > 127; n >>= 7) out += String.fromCharCode(n & 127 | 128);
    out += String.fromCharCode(n);
    i = j;
  }
  return btoa(out).replace(/=+$/, "");
}
export function decode(text, limit = 60 * 50 * 10) {
  const raw = atob(text), keys = [];
  for (let i = 0; i < raw.length;) {
    const b = raw.charCodeAt(i++);
    let n = 0, shift = 0, q;
    do { if (i >= raw.length) throw new Error("not a replay"); q = raw.charCodeAt(i++); n |= (q & 127) << shift; shift += 7; } while (q > 127 && shift < 28);
    if ((b & 3) === 3 || (b >> 3 & 7) > 6 || b > 127 || n === 0 || keys.length + n > limit) throw new Error("not a replay");
    for (let k = 0; k < n; ++k) keys.push(b);
  }
  if (!keys.length) throw new Error("not a replay");
  return keys;
}

// How many metres in a row two runs (their trails, see run.js) went the same way: the same place to a few centimetres and as fast
// to one step (20 ms) a metre. Whether one of them started later makes no difference.
export function alike(a, b, side = 3) {
  let most = 0, n = 0;
  for (let i = 2; i < Math.min(a.length, b.length); i += 2) {
    const same = Math.abs(a[i + 1] - b[i + 1]) <= side && Math.abs(a[i] - a[i - 2] - (b[i] - b[i - 2])) <= 1;
    n = same ? n + 1 : 0; most = Math.max(most, n);
  }
  return most;
}

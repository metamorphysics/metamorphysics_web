// The table everybody shares (server/README.md): a Google Sheet that plays every run again before it counts. Where it is:
// data/board.json, or ?board=ADDRESS (or none) while trying it out on this computer. Without one, or without a net, the game goes on alone.
const HERE = ["localhost", "127.0.0.1"].includes(location.hostname);

export class Everyone {
  constructor(url) { this.url = url; this.seed = null; this.rows = {}; this.ever = null; this.on = false; this.ip = ""; this.ipReady = null; }
  static async find() {
    let url = HERE ? new URLSearchParams(location.search).get("board") : null;
    if (!url) try { url = (await (await fetch("data/board.json")).json()).url; } catch { /* none */ }
    return url && url !== "none" ? new Everyone(url) : null;
  }
  lookupIp() {
    if (this.ipReady) return this.ipReady;
    const grab = async (u) => {
      const stop = new AbortController(), t = setTimeout(() => stop.abort(), 3500);
      try { const d = await (await fetch(u, { signal: stop.signal })).json(); return typeof d?.ip === "string" ? d.ip : ""; }
      catch { return ""; } finally { clearTimeout(t); }
    };
    this.ipReady = (async () => {
      this.ip = (await grab("https://api.ipify.org?format=json")) || (await grab("https://api64.ipify.org?format=json")) || "";
      return this.ip;
    })();
    return this.ipReady;
  }
  async ask(query, body = null) {
    const stop = new AbortController(), t = setTimeout(() => stop.abort(), 45000);
    try {                                        // (as plain text: Google does not answer the question that JSON would cause first)
      const r = await fetch(this.url + (query ? (this.url.includes("?") ? "&" : "?") + query : ""), body ? { method: "POST", body: JSON.stringify(body), signal: stop.signal } : { signal: stop.signal });
      return await r.json();
    } finally { clearTimeout(t); }
  }
  async load(build) {
    const d = await this.ask("what=top");
    this.on = d.ok === true && d.build === build;          // (another version of the game has its own board)
    if (this.on) { this.seed = d.seed; this.rows = d.rows; this.ever = d.ever || null; }           // (ever: the best of all weeks; an older script in the sheet does not send it)
    return this.on;
  }
  counts(run) { return this.on && run.seed === this.seed + run.stage - 1; }
  send(run, name, build, keys) { return this.ask("", { v: 1, build, seed: run.seed, stage: run.stage, mode: run.mode, keys, name, score: run.rules.score, print: run.print }); }
  async logPlay(payload) {
    if (!this.ip && this.ipReady) await this.ipReady;
    try { return await this.ask("", { kind: "play", ip: this.ip, ...payload }); } catch { return null; }
  }
  run(id) { return this.ask("what=run&id=" + encodeURIComponent(id)); }
  // the table with the computer's runs where nobody is yet
  table(mode, first, which = "week") { return [...((which === "ever" ? this.ever : this.rows)?.[mode] || []), ...first[mode]].sort((a, b) => b.score - a.score).slice(0, 10); }
}

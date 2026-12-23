// The page's picture and sound as a video file, while a run is shown again.
const KINDS = ["video/mp4;codecs=avc1.4D0028,mp4a.40.2", "video/mp4;codecs=avc1.42E01F,mp4a.40.2", "video/mp4", "video/webm;codecs=vp9,opus", "video/webm;codecs=vp8,opus", "video/webm"];
export const kind = () => globalThis.MediaRecorder && HTMLCanvasElement.prototype.captureStream ? KINDS.find((k) => MediaRecorder.isTypeSupported(k)) ?? null : null;

export class Recorder {
  constructor(canvas, sound) {
    this.type = kind(); this.parts = [];
    const stream = canvas.captureStream(60);
    if (sound.ctx) { this.to = sound.ctx.createMediaStreamDestination(); sound.out.connect(this.to); for (const t of this.to.stream.getAudioTracks()) stream.addTrack(t); }
    this.stream = stream; this.sound = sound;
    this.r = new MediaRecorder(stream, { mimeType: this.type, videoBitsPerSecond: 9e6, audioBitsPerSecond: 160000 });
    this.r.ondataavailable = (e) => { if (e.data.size) this.parts.push(e.data); };
    this.r.start(1000);
  }
  async stop() {                                 // the file
    await new Promise((done) => { this.r.onstop = done; this.r.onerror = done; if (this.r.state !== "inactive") this.r.stop(); else done(); });
    if (this.to) this.sound.out.disconnect(this.to);
    this.stream.getTracks().forEach((t) => t.stop());
    const type = this.type.split(";")[0];
    return new Blob(this.parts, { type });
  }
}
// to the phone's share sheet (Save Video, YouTube ...) or into the downloads. From a tap, or the browser refuses
export async function give(blob, name) {
  const file = new File([blob], name, { type: blob.type });
  if (navigator.canShare?.({ files: [file] }) && matchMedia("(pointer: coarse)").matches) {
    try { await navigator.share({ files: [file] }); return "shared"; } catch (e) { if (e.name === "AbortError") return "not shared"; }
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = name; document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  return "saved";
}

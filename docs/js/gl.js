// WebGL2: programs, buffers, the shadow map, and one function for each kind of thing that is drawn. What is where: scene.js.
// Places are in metres on the hill; every shader first subtracts the eye, so that far down the hill nothing trembles.
const LIGHT = [-0.36, -0.46, 0.81];                                  // to the sun: behind the skier, from the right
const norm = (a) => { const l = Math.hypot(...a); return a.map((x) => x / l); };
export const SUN = norm(LIGHT);

const COMMON = `#version 300 es
precision highp float; precision highp int; precision highp sampler2DShadow;
uniform vec3 uEye; uniform mat3 uView; uniform vec4 uProj; uniform vec3 uSun; uniform vec3 uLook; uniform mat3 uLight; uniform vec4 uFog; uniform float uShadowOn;
`;
const VERT = COMMON + `
vec4 project(vec3 rel) { vec3 v = uView * rel; return vec4(v.x * uProj.x, v.y * uProj.y, v.z * uProj.z + uProj.w, -v.z); }
vec4 lightSpace(vec3 rel) { vec3 l = uLight * (rel + uEye - uLook); return vec4(l.xy, l.z, 1.0); }
vec3 turn(vec4 q, vec3 v) { vec3 t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
`;
const FRAG = COMMON + `
uniform sampler2DShadow uShadow;
out vec4 color;
float lit(vec3 rel, vec3 n) {
  if (uShadowOn < 0.5) return 1.0;
  vec3 l = uLight * (rel + uEye - uLook + 0.006 * n), t = l * 0.5 + 0.5;
  if (abs(l.x) > 0.97 || abs(l.y) > 0.97 || abs(l.z) > 0.97) return 1.0;
  float o = 0.8 / float(textureSize(uShadow, 0).x), s = 0.0;
  for (int i = 0; i < 4; ++i) s += texture(uShadow, vec3(t.xy + o * vec2(float(i & 1) * 2.0 - 1.0, float(i >> 1) * 2.0 - 1.0), t.z - 0.0016));
  return s * 0.25;
}
vec3 light(vec3 albedo, vec3 n, float sun) {
  vec3 sky = mix(vec3(0.40, 0.44, 0.52), vec3(0.50, 0.57, 0.68), n.z * 0.5 + 0.5);
  return albedo * (sky + vec3(0.54, 0.47, 0.36) * max(dot(n, uSun), 0.0) * sun);
}
vec3 fog(vec3 c, vec3 rel) { float d = length(rel) * uFog.w; return mix(c, uFog.rgb, 1.0 - exp(-d * d)); }
`;
const SHADERS = {
  sky: [VERT + `out vec3 ray; void main() { vec2 p = vec2(float(gl_VertexID & 1) * 4.0 - 1.0, float(gl_VertexID >> 1) * 4.0 - 1.0);
    gl_Position = vec4(p, 0.99999, 1.0); ray = transpose(uView) * vec3(p / uProj.xy, -1.0); }`,
  FRAG + `in vec3 ray; uniform vec3 uTop; void main() { vec3 r = normalize(ray); float s = max(dot(r, uSun), 0.0);
    color = vec4(mix(uFog.rgb, uTop, smoothstep(0.0, 0.55, r.z)) + 0.10 * vec3(1.0, 0.85, 0.6) * pow(s, 24.0), 1.0); }`],
  far: [VERT + `layout(location=0) in vec3 aPos; layout(location=1) in vec3 aNor; out vec3 n; out float h;
    void main() { n = aNor; h = aPos.z; gl_Position = project(aPos); gl_Position.z = 0.9999 * gl_Position.w; }`,
  FRAG + `in vec3 n; in float h; void main() { vec3 c = light(vec3(0.84, 0.90, 0.98), normalize(n), 1.0); color = vec4(mix(uFog.rgb, c, 0.55 * smoothstep(-30.0, 12.0, h)), 1.0); }`],
  snow: [VERT + `layout(location=0) in vec3 aPos; layout(location=1) in vec4 aNor; layout(location=2) in vec2 aUv; uniform vec3 uTile; uniform float uAlong;
    out vec3 rel; out vec3 n; out vec2 uv; out float shade;
    void main() { rel = aPos + (uTile - uEye); n = aNor.xyz; shade = aNor.w; uv = aUv * 20.0 + vec2(uAlong, 0.0); gl_Position = project(rel); }`,
  FRAG + `in vec3 rel; in vec3 n; in vec2 uv; in float shade; uniform sampler2D uSnow;
    void main() { vec3 m = normalize(n), t = texture(uSnow, uv).rgb; float s = min(lit(rel, m), shade), d = length(rel);
      vec3 c = light(vec3(0.93, 0.965, 1.0) * mix(t, vec3(0.96), smoothstep(6.0, 30.0, d)), m, s);
      vec2 g = floor(uv * 260.0); float r = fract(sin(dot(g, vec2(12.9898, 78.233))) * 43758.5453);          // a grain glitters now and then
      vec3 h = normalize(uSun - normalize(rel)); c += 0.5 * s * step(0.9965, r) * smoothstep(5.0, 1.0, d) * (0.5 + 0.5 * sin(40.0 * r + 9.0 * rel.x + 7.0 * rel.y));
      c += 0.05 * s * pow(max(dot(m, h), 0.0), 40.0);
      color = vec4(fog(c, rel), 1.0); }`],
  thing: [VERT + `layout(location=0) in vec3 aPos; layout(location=1) in vec4 aNor; layout(location=2) in vec4 aCol;
    layout(location=3) in vec4 iPos; layout(location=4) in vec3 iSize; layout(location=5) in vec4 iTint; uniform float uCast;
    out vec3 rel; out vec3 n; out vec3 albedo;
    void main() { float c = cos(iPos.w), s = sin(iPos.w); mat3 r = mat3(c, s, 0, -s, c, 0, 0, 0, 1);
      rel = r * (aPos * iSize) + (iPos.xyz - uEye); n = r * (aNor.xyz / iSize); albedo = aCol.rgb * iTint.rgb;
      gl_Position = uCast > 0.5 ? lightSpace(rel) : project(rel); }`,
  FRAG + `in vec3 rel; in vec3 n; in vec3 albedo; uniform float uCast;
    void main() { if (uCast > 0.5) { color = vec4(1); return; } vec3 m = normalize(n); color = vec4(fog(light(albedo, m, lit(rel, m)), rel), 1.0); }`],
  duck: [VERT + `layout(location=0) in vec3 aPos; layout(location=1) in vec4 aNor; layout(location=2) in vec4 aCol; uniform vec4 uQ[18]; uniform vec3 uP[18]; uniform float uCast;
    out vec3 rel; out vec3 n; out vec3 albedo;
    void main() { int k = int(aCol.w * 255.0 + 0.5); rel = turn(uQ[k], aPos) + (uP[k] - uEye); n = turn(uQ[k], aNor.xyz); albedo = aCol.rgb;
      gl_Position = uCast > 0.5 ? lightSpace(rel) : project(rel); }`,
  FRAG + `in vec3 rel; in vec3 n; in vec3 albedo; uniform float uCast;
    void main() { if (uCast > 0.5) { color = vec4(1); return; } vec3 m = normalize(n), e = normalize(-rel); if (dot(m, e) < 0.0 && !gl_FrontFacing) m = -m;
      float s = lit(rel, m); vec3 h = normalize(uSun + e);
      color = vec4(light(albedo, m, s) + 0.22 * s * pow(max(dot(m, h), 0.0), 36.0) + 0.05 * pow(1.0 - max(dot(m, e), 0.0), 3.0), 1.0); }`],
  track: [VERT + `layout(location=0) in vec4 iAt; layout(location=1) in vec4 iTurn; out vec3 rel; out vec3 n;
    void main() { vec2 c = vec2(float(gl_VertexID & 1) * 2.0 - 1.0, float(gl_VertexID >> 1) * 2.0 - 1.0) * vec2(0.050, 0.0105);
      rel = turn(iTurn, vec3(c, 0.0)) + (iAt.xyz - uEye); n = turn(iTurn, vec3(0, 0, 1)); gl_Position = project(rel); gl_Position.z -= 0.00004 * gl_Position.w; }`,
  FRAG + `in vec3 rel; in vec3 n; void main() { vec3 m = normalize(n); color = vec4(fog(light(vec3(0.80, 0.87, 0.97), m, lit(rel, m)), rel), 1.0); }`],
  flake: [VERT + `layout(location=0) in vec4 aAt; uniform float uHigh; out float a;             // powder: place and size (0: none)
    void main() { vec3 r = aAt.xyz - uEye; gl_Position = aAt.w > 0.0 ? project(r) : vec4(2, 2, 2, 1); gl_PointSize = max(2.0 * aAt.w * uProj.y * uHigh * 0.5 / max(gl_Position.w, 0.1), 1.0); a = 0.9; }`,
  `#version 300 es
    precision mediump float; in float a; out vec4 color; void main() { vec2 p = gl_PointCoord * 2.0 - 1.0; float d = dot(p, p); if (d > 1.0) discard; color = vec4(vec3(1.0), a * (1.0 - 0.7 * d)); }`],
  fall: [VERT + `layout(location=0) in vec4 aAt; layout(location=1) in vec3 aGo; uniform vec4 uWind; uniform float uHigh; out float a;     // snowfall around the camera (uWind.w: time)
    void main() { vec3 A = vec3(7.0, 7.0, 3.6), at = mod(aAt.xyz * A + (aGo + uWind.xyz) * uWind.w - uLook, A) - 0.5 * A; vec3 r = at + uLook - uEye; gl_Position = project(r);
      gl_PointSize = clamp(2.0 * aAt.w * uProj.y * uHigh * 0.5 / max(gl_Position.w, 0.1), 1.0, 40.0); a = 0.85 * smoothstep(0.15, 0.6, gl_Position.w); }`, null],
  paper: [VERT + `layout(location=0) in vec4 aGo; layout(location=1) in vec4 aCol; uniform vec4 uFrom; uniform float uHigh; out vec4 c; out float t;       // confetti (uFrom.w: seconds since)
    void main() { float s = uFrom.w; vec3 r = uFrom.xyz + aGo.xyz * ((1.0 - exp(-1.8 * s)) / 1.8) - vec3(0, 0, 0.55 * s) - uEye; gl_Position = project(r); c = aCol; t = 5.0 * s * aGo.x + float(gl_VertexID);
      gl_PointSize = 3.0 * aGo.w * uProj.y * uHigh * 0.5 / max(gl_Position.w, 0.1); }`,
  `#version 300 es
    precision mediump float; in vec4 c; in float t; out vec4 color; void main() { vec2 p = gl_PointCoord * 2.0 - 1.0; p = mat2(cos(t), sin(t), -sin(t), cos(t)) * p;
      if (abs(p.x) > 0.7 || abs(p.y) > 0.7 * abs(sin(1.7 * t)) + 0.05) discard; color = vec4(c.rgb, 1.0); }`],
  flat: [`#version 300 es
    precision highp float; layout(location=0) in vec4 iBox; layout(location=1) in vec4 iCol; uniform vec2 uSize; out vec4 c;
    void main() { vec2 p = mix(iBox.xy, iBox.zw, vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1))); gl_Position = vec4(p.x / uSize.x * 2.0 - 1.0, 1.0 - p.y / uSize.y * 2.0, 0.0, 1.0); c = iCol; }`,
  `#version 300 es
    precision mediump float; in vec4 c; out vec4 color; void main() { color = c; }`],
};
SHADERS.fall[1] = SHADERS.flake[1];

export class GL {
  constructor(canvas, { shadow = 1024 } = {}) {
    let why = ""; canvas.addEventListener("webglcontextcreationerror", (e) => { why = e.statusMessage || ""; });
    const g = this.g = canvas.getContext("webgl2", { alpha: false, antialias: true, powerPreference: "high-performance", stencil: false });
    if (!g) throw new Error("This browser gives no WebGL 2" + (why ? " (" + why + ")" : "") + ". Restart it, switch its graphics acceleration on, or try another browser.");
    this.canvas = canvas; this.programs = {}; this.shadowSize = shadow;
    for (const [name, [v, f]] of Object.entries(SHADERS)) this.programs[name] = this.program(name, v, f);
    this.tex = g.createTexture(); g.bindTexture(g.TEXTURE_2D, this.tex);
    g.texStorage2D(g.TEXTURE_2D, 1, g.DEPTH_COMPONENT24, shadow, shadow);
    for (const [k, v] of [["TEXTURE_MIN_FILTER", g.LINEAR], ["TEXTURE_MAG_FILTER", g.LINEAR], ["TEXTURE_WRAP_S", g.CLAMP_TO_EDGE], ["TEXTURE_WRAP_T", g.CLAMP_TO_EDGE], ["TEXTURE_COMPARE_MODE", g.COMPARE_REF_TO_TEXTURE], ["TEXTURE_COMPARE_FUNC", g.LEQUAL]]) g.texParameteri(g.TEXTURE_2D, g[k], v);
    this.fbo = g.createFramebuffer(); g.bindFramebuffer(g.FRAMEBUFFER, this.fbo);
    g.framebufferTexture2D(g.FRAMEBUFFER, g.DEPTH_ATTACHMENT, g.TEXTURE_2D, this.tex, 0);
    g.drawBuffers([g.NONE]); g.readBuffer(g.NONE);
    this.shadowOk = g.checkFramebufferStatus(g.FRAMEBUFFER) === g.FRAMEBUFFER_COMPLETE;
    g.bindFramebuffer(g.FRAMEBUFFER, null);
    this.empty = g.createVertexArray();
    g.enable(g.DEPTH_TEST); g.depthFunc(g.LEQUAL);
  }
  program(name, v, f) {
    const g = this.g, p = g.createProgram();
    for (const [type, src] of [[g.VERTEX_SHADER, v], [g.FRAGMENT_SHADER, f]]) {
      const s = g.createShader(type); g.shaderSource(s, src.trim()); g.compileShader(s);
      if (!g.getShaderParameter(s, g.COMPILE_STATUS) && !g.isContextLost()) throw new Error(name + ": " + g.getShaderInfoLog(s));
      g.attachShader(p, s);
    }
    g.linkProgram(p);
    if (!g.getProgramParameter(p, g.LINK_STATUS) && !g.isContextLost()) throw new Error(name + ": " + g.getProgramInfoLog(p));
    const at = {};
    for (let i = 0; i < g.getProgramParameter(p, g.ACTIVE_UNIFORMS); ++i) { const n = g.getActiveUniform(p, i).name; at[n.replace("[0]", "")] = g.getUniformLocation(p, n); }
    return { p, at };
  }
  buffer(data, dynamic = false, target = this.g.ARRAY_BUFFER) {
    const g = this.g, b = g.createBuffer();
    g.bindVertexArray(null); g.bindBuffer(target, b); g.bufferData(target, data, dynamic ? g.DYNAMIC_DRAW : g.STATIC_DRAW);
    return b;
  }
  // attributes: [[place, how many, type, normalized, stride, offset, 1: per instance], ...]
  array(parts, index = null) {
    const g = this.g, a = g.createVertexArray();
    g.bindVertexArray(a);
    for (const [buf, list] of parts) { g.bindBuffer(g.ARRAY_BUFFER, buf); for (const q of list) this.attribute(...q); }
    if (index) g.bindBuffer(g.ELEMENT_ARRAY_BUFFER, index);
    g.bindVertexArray(null);
    return a;
  }
  attribute(at, n, type, normalized, stride, offset, div = 0) {
    const g = this.g;
    g.enableVertexAttribArray(at); g.vertexAttribPointer(at, n, type, normalized, stride, offset); g.vertexAttribDivisor(at, div);
  }
  use(name) {                                    // with what all of them share
    const g = this.g, q = this.programs[name], u = q.at, f = this.frame;
    g.useProgram(q.p);
    if (u.uEye) g.uniform3fv(u.uEye, f.eye);
    if (u.uView) g.uniformMatrix3fv(u.uView, false, f.view);
    if (u.uProj) g.uniform4fv(u.uProj, f.proj);
    if (u.uSun) g.uniform3fv(u.uSun, SUN);
    if (u.uLook) g.uniform3fv(u.uLook, f.look);
    if (u.uLight) g.uniformMatrix3fv(u.uLight, false, f.light);
    if (u.uFog) g.uniform4fv(u.uFog, f.fog);
    if (u.uShadowOn) g.uniform1f(u.uShadowOn, f.shadow ? 1 : 0);
    if (u.uHigh) g.uniform1f(u.uHigh, this.canvas.height);
    return u;
  }
  // eye, where it looks, its up, half the picture's height at distance 1; the shadow map covers `wide` metres around look
  camera(eye, into, up, tall, look, fog, top, wide = 1.7) {
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const f = norm(sub(into, eye)), s = norm(cross(f, up)), u = cross(s, f), near = 0.05, far = 420, aspect = this.canvas.width / this.canvas.height;
    const r = norm(cross([0, 0, 1], SUN)), v = cross(SUN, r), k = 1 / wide, d = -1 / 6;
    this.frame = { eye, look, fog, top, shadow: this.shadowOk, view: [s[0], u[0], -f[0], s[1], u[1], -f[1], s[2], u[2], -f[2]],
      proj: [1 / (tall * aspect), 1 / tall, -(far + near) / (far - near), -2 * far * near / (far - near)],
      light: [r[0] * k, v[0] * k, SUN[0] * d, r[1] * k, v[1] * k, SUN[1] * d, r[2] * k, v[2] * k, SUN[2] * d] };
  }
  shadows(draw) {
    const g = this.g;
    if (!this.shadowOk) return;
    g.activeTexture(g.TEXTURE0); g.bindTexture(g.TEXTURE_2D, null);
    g.bindFramebuffer(g.FRAMEBUFFER, this.fbo); g.viewport(0, 0, this.shadowSize, this.shadowSize); g.clear(g.DEPTH_BUFFER_BIT);
    draw();
    g.bindFramebuffer(g.FRAMEBUFFER, null);
  }
  begin() {
    const g = this.g;
    g.viewport(0, 0, this.canvas.width, this.canvas.height); g.clear(g.DEPTH_BUFFER_BIT);
    g.activeTexture(g.TEXTURE0); g.bindTexture(g.TEXTURE_2D, this.tex);
    for (const q of Object.values(this.programs)) if (q.at.uShadow && !q.set) { g.useProgram(q.p); g.uniform1i(q.at.uShadow, 0); if (q.at.uSnow) g.uniform1i(q.at.uSnow, 1); q.set = true; }
  }
}

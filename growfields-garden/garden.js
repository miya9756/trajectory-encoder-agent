// GrowFields Garden — one scene, two renderers (WebGPU first, WebGL2 fallback).
// Data: data/garden.json + one gzip'd binary per plant, written by tools/export_garden.py.

const NU = 24; // vec4 slots in the uniform block shared by both back ends

// ───────────────────────── shaders ─────────────────────────
// The same maths twice. U[] layout (vec4 each):
//  0-3 viewProj | 4-7 model | 8 bmin.xyz, frac | 9 bext.xyz, frame | 10 size, projPx, vpW, vpH
//  11 time, mode, glowPass, kind | 12 highlight, step, minPx, alpha | 13 light.xyz, nOrgans
//  14 cam.xyz, speedScale | 15 tint.rgb, _ | 16 stem.rgb, _
const GLSL_COMMON = `
vec3 octDec(float w){
  float v = floor(w*65535.0+0.5); float hi = floor(v/256.0); float lo = v-hi*256.0;
  vec2 e = vec2(hi,lo)/255.0*2.0-1.0;
  vec3 n = vec3(e, 1.0-abs(e.x)-abs(e.y));
  float t = max(-n.z,0.0);
  n.x += n.x>=0.0 ? -t : t; n.y += n.y>=0.0 ? -t : t;
  return normalize(n);
}
vec3 ramp(float s){
  vec3 a = vec3(0.16,0.10,0.42), b = vec3(0.86,0.22,0.50), c = vec3(1.0,0.80,0.30);
  return s<0.5 ? mix(a,b,s*2.0) : mix(b,c,s*2.0-1.0);
}`;

const GL_POINT_VS = `#version 300 es
precision highp float; precision highp int;
layout(location=0) in vec4 a0; layout(location=1) in vec4 a1;
layout(location=2) in uvec4 a2; layout(location=3) in vec2 a3;
uniform vec4 U[${NU}];
out vec2 vUv; out vec3 vCol; out float vGlow;
${GLSL_COMMON}
void main(){
  mat4 VP = mat4(U[0],U[1],U[2],U[3]); mat4 M = mat4(U[4],U[5],U[6],U[7]);
  float frac = U[8].w, frame = U[9].w, time = U[11].x, mode = U[11].y, glowPass = U[11].z, kind = U[11].w;
  float stepF = U[12].y;
  vec3 pA = U[8].xyz + a0.xyz*U[9].xyz, pB = U[8].xyz + a1.xyz*U[9].xyz;
  vec3 p = mix(pA,pB,frac);
  vec3 n = normalize(mix(octDec(a0.w), octDec(a1.w), frac));
  float slot = float(a2.x & 127u), tip = float(a2.x >> 7u), birth = float(a2.y), death = float(a2.z), rnd = float(a2.w)/255.0;
  float vis = 1.0, young = 0.0;
  if (birth > 0.5) { vis = smoothstep(birth-stepF, birth-stepF+1.0, frame); young = 1.0 - smoothstep(birth-stepF, birth+stepF, frame); }
  if (death < 254.5) { float d = smoothstep(death, death+stepF, frame); vis *= 1.0-d; p.z -= d*d*0.25*U[9].z; }
  if (kind > 0.5) {
    p += vec3(sin(time*0.21+rnd*40.0), cos(time*0.17+rnd*23.0), sin(time*0.13+rnd*11.0)*0.6)*0.35;
  }
  vec4 w = M*vec4(p,1.0);
  vec3 nw = normalize(mat3(M)*n);
  vec3 V = normalize(U[14].xyz - w.xyz), L = normalize(U[13].xyz);
  float speed = clamp(length(pB-pA)*U[14].w, 0.0, 1.0);
  float nOrg = max(U[13].w-1.0, 1.0);
  float age = clamp((slot-1.0)/nOrg, 0.0, 1.0);
  vec3 leaf = mix(vec3(0.05,0.42,0.33), vec3(0.62,0.92,0.22), age) * U[15].rgb;
  vec3 base = slot < 0.5 ? U[16].rgb : leaf;
  if (mode > 0.5 && mode < 1.5) base = ramp(speed);
  if (mode > 1.5) base = nw*0.5+0.5;
  float ndl = abs(dot(nw,L));
  float shade = 0.46 + 0.86*ndl + 0.30*pow(1.0-abs(dot(nw,V)),2.0);
  vec3 col = base*shade*(0.9+0.2*rnd);
  col += vec3(1.0,0.95,0.7)*(young*0.22 + tip*0.25);
  float size = U[10].x * mix(0.45,1.0,vis) * (1.0 + 0.6*tip);
  float glow = (0.010 + 0.22*speed*speed + 0.20*young + 0.10*tip) * U[12].w;
  if (kind > 0.5) {
    float tw = 0.5+0.5*sin(time*(0.8+rnd*1.7)+rnd*50.0);
    col = mix(vec3(1.0,0.82,0.42), vec3(0.6,1.0,0.7), rnd); glow = 0.03+0.34*tw*tw*tw; size = U[10].x*(0.45+0.8*rnd);
  }
  col = mix(col, col*1.35+0.06, U[12].x);
  if (glowPass > 0.5) size *= 3.4;
  vec4 c = VP*w;
  float px = max(size*U[10].y/max(c.w,1e-4), U[12].z*(glowPass>0.5?3.0:1.0));
  c.xy += a3*px*2.0/U[10].zw*c.w;
  if (vis < 0.004) c = vec4(2.0,2.0,2.0,1.0);
  gl_Position = c; vUv = a3; vCol = col; vGlow = glow*vis;
}`;
const GL_POINT_FS = `#version 300 es
precision highp float;
uniform vec4 U[${NU}];
in vec2 vUv; in vec3 vCol; in float vGlow; out vec4 o;
void main(){
  float r2 = dot(vUv,vUv);
  if (U[11].z > 0.5) { float a = exp(-r2*4.5)*vGlow; if (r2>1.0) a = 0.0; o = vec4(vCol*a, a); return; }
  if (r2 > 1.0) discard;
  float hl = exp(-dot(vUv-vec2(-0.3,0.35),vUv-vec2(-0.3,0.35))*7.0);
  o = vec4(vCol*(1.0-0.5*r2) + hl*0.10, 1.0);
}`;
// ground: U 0-3 viewProj | 4 time, radius, growth, nPlants | 5.. plants (x, z, radius, glow)
const GL_GROUND_VS = `#version 300 es
precision highp float;
layout(location=3) in vec2 a3; uniform vec4 U[${NU}]; out vec2 vP;
void main(){ vP = a3*U[4].y; gl_Position = mat4(U[0],U[1],U[2],U[3])*vec4(vP.x,0.0,vP.y,1.0); }`;
const GROUND_BODY_GLSL = `
  float R = U[4].y, r = length(vP), time = U[4].x;
  float fade = smoothstep(R, R*0.25, r);
  float ang = atan(vP.y, vP.x);
  // phyllotaxis-flavoured floor: rings + golden-angle spokes, drawn thin
  float rings = smoothstep(0.035, 0.0, abs(fract(sqrt(r)*2.6 - time*0.01)-0.5)-0.47);
  vec2 g = fract(vP*2.5)-0.5; float dots = smoothstep(0.07,0.02,length(g));
  vec3 col = vec3(0.020,0.045,0.040) + vec3(0.05,0.12,0.10)*rings*0.55 + vec3(0.10,0.22,0.17)*dots*0.5;
  float lit = 0.0;
  for (int i=0;i<12;i++){ vec4 pl = U[5+i]; if (pl.z<=0.0) continue;
    float d = length(vP-pl.xy)/pl.z;
    lit += exp(-d*d*1.6)*pl.w;
    col *= 1.0 - 0.55*exp(-d*d*9.0)*min(pl.w*3.0,1.0);
    col += vec3(0.30,0.55,0.30)*smoothstep(0.03,0.0,abs(d-1.0-0.04*sin(ang*0.0+time*0.6)))*0.10*pl.w;
  }
  col += vec3(0.10,0.26,0.17)*lit*0.55;
  float a = fade;
`;
const GL_GROUND_FS = `#version 300 es
precision highp float; uniform vec4 U[${NU}]; in vec2 vP; out vec4 o;
void main(){ ${GROUND_BODY_GLSL} o = vec4(col*a, a); }`;

const WGSL_POINT = `
struct UB { v: array<vec4f, ${NU}> };
@group(0) @binding(0) var<uniform> u: UB;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) col: vec3f, @location(2) glow: f32 };
fn octDec(w: f32) -> vec3f {
  let v = floor(w*65535.0+0.5); let hi = floor(v/256.0); let lo = v-hi*256.0;
  let e = vec2f(hi,lo)/255.0*2.0-1.0;
  var n = vec3f(e, 1.0-abs(e.x)-abs(e.y));
  let t = max(-n.z,0.0);
  n.x += select(t,-t,n.x>=0.0); n.y += select(t,-t,n.y>=0.0);
  return normalize(n);
}
fn ramp(s: f32) -> vec3f {
  let a = vec3f(0.16,0.10,0.42); let b = vec3f(0.86,0.22,0.50); let c = vec3f(1.0,0.80,0.30);
  if (s < 0.5) { return mix(a,b,s*2.0); }
  return mix(b,c,s*2.0-1.0);
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) a0: vec4f, @location(1) a1: vec4f, @location(2) a2: vec4u) -> VO {
  var corners = array<vec2f,6>(vec2f(-1.,-1.),vec2f(1.,-1.),vec2f(1.,1.),vec2f(-1.,-1.),vec2f(1.,1.),vec2f(-1.,1.));
  let a3 = corners[vi];
  let VP = mat4x4f(u.v[0],u.v[1],u.v[2],u.v[3]); let M = mat4x4f(u.v[4],u.v[5],u.v[6],u.v[7]);
  let frac = u.v[8].w; let frame = u.v[9].w; let time = u.v[11].x; let mode = u.v[11].y; let glowPass = u.v[11].z; let kind = u.v[11].w;
  let stepF = u.v[12].y;
  let pA = u.v[8].xyz + a0.xyz*u.v[9].xyz; let pB = u.v[8].xyz + a1.xyz*u.v[9].xyz;
  var p = mix(pA,pB,frac);
  let n = normalize(mix(octDec(a0.w), octDec(a1.w), frac));
  let slot = f32(a2.x & 127u); let tip = f32(a2.x >> 7u); let birth = f32(a2.y); let death = f32(a2.z); let rnd = f32(a2.w)/255.0;
  var vis = 1.0; var young = 0.0;
  if (birth > 0.5) { vis = smoothstep(birth-stepF, birth-stepF+1.0, frame); young = 1.0 - smoothstep(birth-stepF, birth+stepF, frame); }
  if (death < 254.5) { let d = smoothstep(death, death+stepF, frame); vis *= 1.0-d; p.z -= d*d*0.25*u.v[9].z; }
  if (kind > 0.5) {
    p += vec3f(sin(time*0.21+rnd*40.0), cos(time*0.17+rnd*23.0), sin(time*0.13+rnd*11.0)*0.6)*0.35;
  }
  let w = M*vec4f(p,1.0);
  let nw = normalize((M*vec4f(n,0.0)).xyz);
  let V = normalize(u.v[14].xyz - w.xyz); let L = normalize(u.v[13].xyz);
  let speed = clamp(length(pB-pA)*u.v[14].w, 0.0, 1.0);
  let nOrg = max(u.v[13].w-1.0, 1.0);
  let age = clamp((slot-1.0)/nOrg, 0.0, 1.0);
  let leaf = mix(vec3f(0.05,0.42,0.33), vec3f(0.62,0.92,0.22), age) * u.v[15].rgb;
  var base = leaf;
  if (slot < 0.5) { base = u.v[16].rgb; }
  if (mode > 0.5 && mode < 1.5) { base = ramp(speed); }
  if (mode > 1.5) { base = nw*0.5+0.5; }
  let ndl = abs(dot(nw,L));
  let shade = 0.46 + 0.86*ndl + 0.30*pow(1.0-abs(dot(nw,V)),2.0);
  var col = base*shade*(0.9+0.2*rnd);
  col += vec3f(1.0,0.95,0.7)*(young*0.22 + tip*0.25);
  var size = u.v[10].x * mix(0.45,1.0,vis) * (1.0 + 0.6*tip);
  var glow = (0.010 + 0.22*speed*speed + 0.20*young + 0.10*tip) * u.v[12].w;
  if (kind > 0.5) {
    let tw = 0.5+0.5*sin(time*(0.8+rnd*1.7)+rnd*50.0);
    col = mix(vec3f(1.0,0.82,0.42), vec3f(0.6,1.0,0.7), rnd); glow = 0.03+0.34*tw*tw*tw; size = u.v[10].x*(0.45+0.8*rnd);
  }
  col = mix(col, col*1.35+0.06, u.v[12].x);
  var minPx = u.v[12].z;
  if (glowPass > 0.5) { size *= 3.4; minPx *= 3.0; }
  var c = VP*w;
  let px = max(size*u.v[10].y/max(c.w,1e-4), minPx);
  c = vec4f(c.xy + a3*px*2.0/u.v[10].zw*c.w, c.zw);
  if (vis < 0.004) { c = vec4f(2.0,2.0,2.0,1.0); }
  var o: VO; o.pos = c; o.uv = a3; o.col = col; o.glow = glow*vis; return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let r2 = dot(i.uv,i.uv);
  if (u.v[11].z > 0.5) { var a = exp(-r2*4.5)*i.glow; if (r2>1.0) { a = 0.0; } return vec4f(i.col*a, a); }
  if (r2 > 1.0) { discard; }
  let q = i.uv-vec2f(-0.3,0.35);
  let hl = exp(-dot(q,q)*7.0);
  return vec4f(i.col*(1.0-0.5*r2) + hl*0.10, 1.0);
}`;
const WGSL_GROUND = `
struct UB { v: array<vec4f, ${NU}> };
@group(0) @binding(0) var<uniform> u: UB;
struct VO { @builtin(position) pos: vec4f, @location(0) p: vec2f };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> VO {
  var corners = array<vec2f,6>(vec2f(-1.,-1.),vec2f(1.,-1.),vec2f(1.,1.),vec2f(-1.,-1.),vec2f(1.,1.),vec2f(-1.,1.));
  var o: VO; o.p = corners[vi]*u.v[4].y;
  o.pos = mat4x4f(u.v[0],u.v[1],u.v[2],u.v[3])*vec4f(o.p.x,0.0,o.p.y,1.0); return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let vP = i.p; let R = u.v[4].y; let r = length(vP); let time = u.v[4].x;
  let fade = smoothstep(R, R*0.25, r);
  let rings = smoothstep(0.035, 0.0, abs(fract(sqrt(r)*2.6 - time*0.01)-0.5)-0.47);
  let g = fract(vP*2.5)-0.5; let dots = smoothstep(0.07,0.02,length(g));
  var col = vec3f(0.020,0.045,0.040) + vec3f(0.05,0.12,0.10)*rings*0.55 + vec3f(0.10,0.22,0.17)*dots*0.5;
  var lit = 0.0;
  for (var k=0; k<12; k++) { let pl = u.v[5+k]; if (pl.z<=0.0) { continue; }
    let d = length(vP-pl.xy)/pl.z;
    lit += exp(-d*d*1.6)*pl.w;
    col *= 1.0 - 0.55*exp(-d*d*9.0)*min(pl.w*3.0,1.0);
    col += vec3f(0.30,0.55,0.30)*smoothstep(0.03,0.0,abs(d-1.0-0.04*sin(time*0.6)))*0.10*pl.w;
  }
  col += vec3f(0.10,0.26,0.17)*lit*0.55;
  return vec4f(col*fade, fade);
}`;

// ───────────────────────── maths ─────────────────────────
const M4 = {
  mul(a, b) { const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; }
    return o; },
  persp(fovy, aspect, near, far, zo) { const f = 1 / Math.tan(fovy / 2), o = new Float32Array(16);
    o[0] = f / aspect; o[5] = f; o[11] = -1;
    if (zo) { o[10] = far / (near - far); o[14] = far * near / (near - far); }
    else { o[10] = (far + near) / (near - far); o[14] = 2 * far * near / (near - far); }
    return o; },
  lookAt(e, t, up) { const z = norm(sub(e, t)), x = norm(cross(up, z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]); },
};
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

// plant local (mm, z up) → world (y up): translate to anchor, spin about the vertical, scale, place
function plantModel(anchor, yaw, s, pos) {
  const c = Math.cos(yaw), sn = Math.sin(yaw);
  // world.x = s*( c*x' + sn*y'), world.y = s*z', world.z = s*(-sn*x' + c*y')   with x' = x-ax …
  const m = new Float32Array(16);
  m[0] = s * c; m[1] = 0; m[2] = -s * sn;
  m[4] = s * sn; m[5] = 0; m[6] = s * c;
  m[8] = 0; m[9] = s; m[10] = 0;
  m[12] = pos[0] - (m[0] * anchor[0] + m[4] * anchor[1] + m[8] * anchor[2]);
  m[13] = pos[1] - (m[1] * anchor[0] + m[5] * anchor[1] + m[9] * anchor[2]);
  m[14] = pos[2] - (m[2] * anchor[0] + m[6] * anchor[1] + m[10] * anchor[2]);
  m[15] = 1; return m;
}

// ───────────────────────── back ends ─────────────────────────
async function makeWebGPU(canvas, offscreen) {
  if (!navigator.gpu) throw new Error('navigator.gpu missing');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('no WebGPU adapter');
  const device = await adapter.requestDevice();
  const bail = (why) => { console.warn('WebGPU problem, switching to WebGL2:', why); const p = new URLSearchParams(location.search);
    if (p.get('backend') === 'webgl2') return; p.set('backend', 'webgl2'); location.search = p.toString(); };
  device.addEventListener('uncapturederror', (e) => bail(e.error?.message || 'uncaptured error'));
  device.lost.then((info) => { if (info.reason !== 'destroyed') bail('device lost: ' + info.message); });
  // `offscreen` (?debug=readback) never touches the canvas: frames go to a texture and are read back
  const ctx = offscreen ? null : canvas.getContext('webgpu');
  const format = offscreen ? 'rgba8unorm' : navigator.gpu.getPreferredCanvasFormat();
  ctx?.configure({ device, format, alphaMode: 'opaque' });
  const bgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }] });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
  const pm = device.createShaderModule({ code: WGSL_POINT }), gm = device.createShaderModule({ code: WGSL_GROUND });
  for (const m of [pm, gm]) { const info = await m.getCompilationInfo(); for (const msg of info.messages) if (msg.type === 'error') throw new Error('WGSL: ' + msg.message + ' @' + msg.lineNum); }
  const vbufs = [
    { arrayStride: 8, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'unorm16x4' }] },
    { arrayStride: 8, stepMode: 'instance', attributes: [{ shaderLocation: 1, offset: 0, format: 'unorm16x4' }] },
    { arrayStride: 4, stepMode: 'instance', attributes: [{ shaderLocation: 2, offset: 0, format: 'uint8x4' }] },
  ];
  const add = { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } };
  const pre = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
  const mk = (module, buffers, blend, depthWrite) => device.createRenderPipeline({
    layout, vertex: { module, entryPoint: 'vs', buffers }, fragment: { module, entryPoint: 'fs', targets: [{ format, blend }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth24plus', depthWriteEnabled: depthWrite, depthCompare: 'less-equal' },
  });
  const pSolid = mk(pm, vbufs, undefined, true), pGlow = mk(pm, vbufs, add, false), pGround = mk(gm, [], pre, false);
  let depth = null, dw = 0, dh = 0;
  const mkU = () => { const buf = device.createBuffer({ size: NU * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    return { buf, bind: device.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: buf } }] }) }; };
  const groundU = mkU();
  return {
    name: 'WebGPU', zo: true, offscreen: !!offscreen,
    upload(frames, stat) {
      const fb = device.createBuffer({ size: frames.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(fb, 0, frames);
      const sb = device.createBuffer({ size: stat.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(sb, 0, stat);
      return { fb, sb, u: [mkU(), mkU()] };
    },
    frame(w, h, groundData, draws, target) {
      if (w !== dw || h !== dh) { depth?.destroy(); depth = device.createTexture({ size: [w, h], format: 'depth24plus', usage: GPUTextureUsage.RENDER_ATTACHMENT }); dw = w; dh = h; }
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view: target || ctx.getCurrentTexture().createView(), clearValue: { r: 0.012, g: 0.022, b: 0.024, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
        depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      });
      device.queue.writeBuffer(groundU.buf, 0, groundData);
      pass.setPipeline(pGround); pass.setBindGroup(0, groundU.bind); pass.draw(6);
      for (let glow = 0; glow < 2; glow++) {
        pass.setPipeline(glow ? pGlow : pSolid);
        for (const d of draws) {
          const data = glow ? d.uGlow : d.uSolid; if (!data) continue;
          const g = d.gpu, ub = g.u[glow];
          device.queue.writeBuffer(ub.buf, 0, data);
          pass.setBindGroup(0, ub.bind);
          pass.setVertexBuffer(0, g.fb, d.fA * d.n * 8, d.n * 8);
          pass.setVertexBuffer(1, g.fb, d.fB * d.n * 8, d.n * 8);
          pass.setVertexBuffer(2, g.sb);
          pass.draw(6, d.n);
        }
      }
      pass.end(); device.queue.submit([enc.finish()]);
    },
    // ?debug=readback — render one frame off screen and hand the pixels back (used to check this
    // path on machines whose compositor cannot present a WebGPU canvas, e.g. headless Chrome)
    async readback(w, h, groundData, draws) {
      const tex = device.createTexture({ size: [w, h], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      this.frame(w, h, groundData, draws, tex.createView());
      const bpr = Math.ceil(w * 4 / 256) * 256, buf = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const enc = device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: bpr }, [w, h]); device.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(buf.getMappedRange()), out = new Uint8ClampedArray(w * h * 4), swap = format.startsWith('bgra');
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * bpr + x * 4, o = (y * w + x) * 4;
        out[o] = src[i + (swap ? 2 : 0)]; out[o + 1] = src[i + 1]; out[o + 2] = src[i + (swap ? 0 : 2)]; out[o + 3] = 255; }
      buf.unmap(); tex.destroy(); return new ImageData(out, w, h);
    },
  };
}

function makeWebGL2(canvas) {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
  if (!gl) throw new Error('WebGL2 unavailable');
  const prog = (vs, fs) => { const p = gl.createProgram();
    for (const [t, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) { const s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error('GLSL: ' + gl.getShaderInfoLog(s)); gl.attachShader(p, s); }
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error('link: ' + gl.getProgramInfoLog(p));
    return { p, U: gl.getUniformLocation(p, 'U') }; };
  const pt = prog(GL_POINT_VS, GL_POINT_FS), gr = prog(GL_GROUND_VS, GL_GROUND_FS);
  const quad = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, quad);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1]), gl.STATIC_DRAW);
  const gvao = gl.createVertexArray(); gl.bindVertexArray(gvao);
  gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0); gl.bindVertexArray(null);
  return {
    name: 'WebGL2', zo: false,
    upload(frames, stat) {
      const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
      const fb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, fb); gl.bufferData(gl.ARRAY_BUFFER, frames, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0); gl.vertexAttribDivisor(0, 1); gl.enableVertexAttribArray(1); gl.vertexAttribDivisor(1, 1);
      const sb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, sb); gl.bufferData(gl.ARRAY_BUFFER, stat, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(2); gl.vertexAttribIPointer(2, 4, gl.UNSIGNED_BYTE, 4, 0); gl.vertexAttribDivisor(2, 1);
      gl.bindBuffer(gl.ARRAY_BUFFER, quad); gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      return { vao, fb };
    },
    frame(w, h, groundData, draws) {
      gl.viewport(0, 0, w, h); gl.clearColor(0.012, 0.022, 0.024, 1); gl.clearDepth(1);
      gl.depthMask(true); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.disable(gl.CULL_FACE);
      gl.useProgram(gr.p); gl.uniform4fv(gr.U, groundData); gl.bindVertexArray(gvao);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.useProgram(pt.p);
      for (let glow = 0; glow < 2; glow++) {
        if (glow) { gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE); gl.depthMask(false); } else { gl.disable(gl.BLEND); gl.depthMask(true); }
        for (const d of draws) {
          const data = glow ? d.uGlow : d.uSolid; if (!data) continue;
          gl.uniform4fv(pt.U, data); gl.bindVertexArray(d.gpu.vao); gl.bindBuffer(gl.ARRAY_BUFFER, d.gpu.fb);
          gl.vertexAttribPointer(0, 4, gl.UNSIGNED_SHORT, true, 8, d.fA * d.n * 8);
          gl.vertexAttribPointer(1, 4, gl.UNSIGNED_SHORT, true, 8, d.fB * d.n * 8);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, d.n);
        }
      }
      gl.bindVertexArray(null); gl.depthMask(true);
    },
  };
}

// ───────────────────────── data ─────────────────────────
async function fetchPlant(url, onBytes) {
  const res = await fetch(url); if (!res.ok) throw new Error(url + ' ' + res.status);
  let buf = new Uint8Array(await res.arrayBuffer()); onBytes?.(buf.byteLength);
  if (buf[0] === 0x1f && buf[1] === 0x8b) { // still gzip'd (the usual case on static hosts)
    const ds = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
    buf = new Uint8Array(await new Response(ds).arrayBuffer());
  }
  return buf;
}
function decodePlant(buf, N, F) {
  const stat = buf.slice(0, N * 4), M = F * N * 4, lo = buf.subarray(N * 4, N * 4 + M), hi = buf.subarray(N * 4 + M, N * 4 + 2 * M);
  const fr = new Uint16Array(M);
  for (let i = 0; i < M; i++) fr[i] = lo[i] | (hi[i] << 8);
  const row = N * 4;
  for (let f = 1; f < F; f++) { const o = f * row, p = o - row;
    for (let i = 0; i < row; i += 4) { fr[o + i] += fr[p + i]; fr[o + i + 1] += fr[p + i + 1]; fr[o + i + 2] += fr[p + i + 2]; } }
  return { stat, frames: fr };
}

const SPECIES = {
  maize: { label: 'Maize', latin: 'Zea mays', tint: [1.05, 1.0, 0.72], stem: [0.93, 0.74, 0.36] },
  sorghum: { label: 'Sorghum', latin: 'Sorghum bicolor', tint: [0.86, 1.0, 0.88], stem: [0.90, 0.58, 0.40] },
  tobacco: { label: 'Tobacco', latin: 'Nicotiana benthamiana', tint: [0.80, 1.0, 1.12], stem: [0.80, 0.78, 0.50] },
  tomato: { label: 'Tomato', latin: 'Solanum lycopersicum', tint: [1.12, 0.98, 0.66], stem: [0.72, 0.84, 0.42] },
};
function describe(name) {
  const m = name.match(/^([a-z]+)\d*_([a-z]+)_plant(\d+)$/) || [null, name, '', ''];
  const sp = SPECIES[m[1]] || SPECIES.maize;
  return { species: m[1], sp, treatment: m[2], idx: m[3], title: `${sp.label} · ${m[2]} ${m[3]}` };
}

// ───────────────────────── app ─────────────────────────
const $ = (s) => document.querySelector(s);
let canvas = $('#scene');
const state = {
  u: 0, playing: true, hold: 0, mode: 0, glow: true, time: 0,
  cam: { yaw: -0.5, pitch: 1.05, dist: 19, target: [0, 1.05, 0] },
  goal: { yaw: 0.6, pitch: 0.36, dist: 11.5, target: [0, 1.05, 0] },
  focus: -1, lastInput: -1e9, drag: null, plants: [], loadedBytes: 0, totalBytes: 1,
};
const GROW_SECONDS = 16, HOLD_SECONDS = 3.5;

async function main() {
  const params = new URLSearchParams(location.search), want = params.get('backend');
  if (params.has('u')) { state.u = clamp(+params.get('u') || 0, 0, 1); state.playing = false; }
  let debugShot = params.get('debug') === 'readback';
  if (params.has('embed')) { document.body.classList.add('embed'); state.embed = true; } // for an <iframe> on another page: scene and controls only
  const poster = params.has('poster');
  if (poster) {
    document.body.classList.add('poster', 'poster-' + (params.get('poster') || 'clean'));
    for (const k of ['yaw', 'pitch', 'dist']) if (params.has(k)) state.goal[k] = +params.get(k);
    if (params.has('ty')) state.goal.target[1] = +params.get('ty');
    Object.assign(state.cam, { yaw: state.goal.yaw, pitch: state.goal.pitch, dist: state.goal.dist, target: [...state.goal.target] });
    state.lastInput = 1e9; state.poster = true; state.shift = params.has('shift') ? +params.get('shift') : null; state.lift = params.has('lift') ? +params.get('lift') : null;
    if (params.has('mode')) state.mode = +params.get('mode');
    state.soloName = params.get('solo');
    // frame-exact capture for video: set growth, camera yaw and clock, resolve once it is on screen
    window.gardenFrame = (u, yaw, t) => new Promise((res) => { state.u = clamp(u, 0, 1); state.playing = false;
      if (yaw != null) state.cam.yaw = state.goal.yaw = yaw; state.fixedTime = t;
      requestAnimationFrame(() => requestAnimationFrame(() => res(true))); });
  }
  let be = null, note = '';
  if (want !== 'webgl2') {
    try { be = await makeWebGPU(canvas, debugShot); } catch (e) {
      note = String(e.message || e); console.warn('WebGPU unavailable, using WebGL2:', note);
      const fresh = canvas.cloneNode(); canvas.replaceWith(fresh); canvas = fresh; // a canvas that handed out a WebGPU context cannot give a WebGL one
    }
  }
  if (!be) be = makeWebGL2(canvas);
  const badge = $('#backend'); badge.textContent = be.name; badge.dataset.be = be.name;
  badge.title = be.name === 'WebGPU' ? 'Rendering with WebGPU — click for the WebGL2 path' : 'Rendering with WebGL2' + (note ? ` (WebGPU: ${note})` : '') + ' — click to try WebGPU';
  badge.onclick = () => { const p = new URLSearchParams(location.search); p.set('backend', be.name === 'WebGPU' ? 'webgl2' : 'webgpu'); location.search = p.toString(); };

  const garden = await (await fetch('data/garden.json')).json();
  // ?only=name,name… keeps just those plants; the bed re-arranges itself around them
  if (params.has('only')) { const keep = params.get('only').split(','); garden.plants = garden.plants.filter((p) => keep.includes(p.name)); }
  $('#stat-steps').textContent = garden.n_steps ? `${(garden.n_steps / 1000).toFixed(0)}k steps each` : '';
  state.totalBytes = garden.plants.reduce((s, p) => s + p.bytes, 0);

  // phyllotaxis bed: tallest plants at the heart of the spiral
  const big = (p) => Math.max(...p.bbox_ext);
  const order = garden.plants.map((p, i) => i).sort((a, b) => big(garden.plants[b]) - big(garden.plants[a]));
  const hMax = Math.max(...garden.plants.map(big));
  const GA = Math.PI * (3 - Math.sqrt(5));
  order.forEach((pi, k) => {
    const meta = garden.plants[pi], d = describe(meta.name);
    const r = garden.plants.length === 1 ? 0 : 1.18 * Math.sqrt(k + 0.55), th = k * GA + 0.4;
    const s = (1.15 + 1.25 * (big(meta) / hMax)) / big(meta), worldH = s * meta.bbox_ext[2]; // small species are magnified, never past the big ones
    const pos = [r * Math.cos(th), 0, r * Math.sin(th)];
    const anchor = [meta.stem_base[0], meta.stem_base[1], meta.bbox_min[2]];
    const P = {
      meta, d, pos, s, worldH, loaded: false, appear: 0, gpu: null,
      model: plantModel(anchor, th * 1.7, s, pos),
      radius: 0.5 * s * Math.hypot(meta.bbox_ext[0], meta.bbox_ext[1]) * 0.75,
      uSolid: new Float32Array(NU * 4), uGlow: new Float32Array(NU * 4), label: null,
    };
    state.plants.push(P);
    const el = document.createElement('button'); el.className = 'tag'; el.type = 'button';
    el.innerHTML = `<b>${d.sp.label}</b><i>${d.treatment} ${d.idx}</i><span class="day"></span>`;
    el.onclick = () => focusPlant(state.plants.indexOf(P));
    $('#tags').appendChild(el); P.label = el;
  });
  canvas.setAttribute('aria-label', `${garden.plants.length} point-cloud plants growing on a dark circular bed`);
  // magnified (small) species get finer points, or their dense clouds turn to blobs
  const sMin = Math.min(...state.plants.map((p) => p.s));
  for (const p of state.plants) p.fine = clamp(Math.sqrt(sMin / p.s), 0.58, 1);
  $('#stat-plants').textContent = garden.plants.length;
  $('#stat-organs').textContent = garden.plants.reduce((s, p) => s + p.organs.length, 0);
  $('#stat-points').textContent = garden.plants.reduce((s, p) => s + p.n_points, 0).toLocaleString('en-US');

  // fireflies ride the same pipeline as a synthetic "plant" with one frame
  { const n = 420, fr = new Uint16Array(n * 8), st = new Uint8Array(n * 4);
    for (let i = 0; i < n; i++) { const a = Math.random() * 6.283, r = Math.sqrt(Math.random());
      fr[i * 4] = fr[n * 4 + i * 4] = (0.5 + 0.5 * r * Math.cos(a)) * 65535; fr[i * 4 + 1] = fr[n * 4 + i * 4 + 1] = (0.5 + 0.5 * r * Math.sin(a)) * 65535;
      fr[i * 4 + 2] = fr[n * 4 + i * 4 + 2] = Math.pow(Math.random(), 1.6) * 65535; fr[i * 4 + 3] = fr[n * 4 + i * 4 + 3] = 32896;
      st[i * 4] = 1; st[i * 4 + 1] = 0; st[i * 4 + 2] = 255; st[i * 4 + 3] = Math.random() * 256; }
    state.flies = { n, gpu: be.upload(fr, st), u: new Float32Array(NU * 4) }; }

  // stream the plants in, nearest the centre first
  (async () => {
    for (const P of state.plants) {
      try {
        const buf = await fetchPlant('data/' + P.meta.file, (b) => { state.loadedBytes += b; });
        const { stat, frames } = decodePlant(buf, P.meta.n_points, P.meta.n_frames);
        P.gpu = be.upload(frames, stat); P.loaded = true; P.t0 = state.time;
      } catch (e) { console.error(e); P.label.classList.add('failed'); }
      const done = state.plants.filter((p) => p.loaded).length;
      $('#loading').textContent = done < state.plants.length ? `growing ${done}/${state.plants.length}` : '';
      if (done === state.plants.length) $('#loading').classList.add('done');
    }
  })();

  bindUI();
  if (!state.playing) { $('#play').classList.add('paused'); $('#time').value = Math.round(state.u * 1000); }
  let last = performance.now();
  const ground = new Float32Array(NU * 4);
  function tick(now) {
    const dt = clamp((now - last) / 1000, 0, debugShot ? 2 : 0.05); last = now; state.time += dt;
    if (state.fixedTime != null) state.time = state.fixedTime; // the first rAF stamp can precede `last`
    // timeline
    if (state.playing) {
      if (state.u >= 1) { state.hold += dt; if (state.hold > HOLD_SECONDS) { state.u = 0; state.hold = 0; } }
      else state.u = Math.min(1, state.u + dt / GROW_SECONDS);
      $('#time').value = Math.round(state.u * 1000);
    }
    // camera
    const c = state.cam, g = state.goal, k = 1 - Math.exp(-dt * (state.time < 4 ? 1.5 : 4));
    if (!state.drag && state.time - state.lastInput > 4) g.yaw += dt * 0.055;
    c.yaw = lerp(c.yaw, g.yaw, k); c.pitch = lerp(c.pitch, g.pitch, k); c.dist = lerp(c.dist, g.dist, k);
    for (let i = 0; i < 3; i++) c.target[i] = lerp(c.target[i], g.target[i], k);
    const dpr = Math.min(window.devicePixelRatio || 1, state.poster ? 4 : 2), w = Math.max(2, Math.floor(canvas.clientWidth * dpr)), h = Math.max(2, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const eye = [c.target[0] + c.dist * Math.cos(c.pitch) * Math.sin(c.yaw), c.target[1] + c.dist * Math.sin(c.pitch), c.target[2] + c.dist * Math.cos(c.pitch) * Math.cos(c.yaw)];
    const fovy = 0.62, proj = M4.persp(fovy, w / h, 0.1, 80, be.zo), view = M4.lookAt(eye, c.target, [0, 1, 0]);
    const wide = w / h > 1.25, wantShift = state.shift != null ? state.shift : !wide ? 0 : state.focus >= 0 ? 0.16 : state.embed ? 0 : -Math.min(0.32, 330 / canvas.clientWidth);
    state.shiftNow = state.poster || state.shiftNow == null ? wantShift : lerp(state.shiftNow, wantShift, k); proj[8] = state.shiftNow; // room for the title, or for the plant card
    proj[9] = state.lift != null ? state.lift : (w < h && state.focus >= 0 ? -0.3 : 0.06); // slightly low; on a phone a focused plant rides above its card
    const vp = M4.mul(proj, view);
    const projPx = (h / 2) / Math.tan(fovy / 2);

    ground.fill(0); ground.set(vp, 0); ground[16] = state.time; ground[17] = 9.5; ground[18] = state.u; ground[19] = state.plants.length;
    const draws = [];
    state.plants.forEach((P, i) => {
      if (state.soloName && P.meta.name !== state.soloName) { P.label.style.opacity = 0; return; }
      if (state.soloName && !state.soloSet && P.loaded) { state.soloSet = true;
        state.cam.target = state.goal.target = [P.pos[0], P.worldH * (params.has('ty') ? +params.get('ty') : 0.5), P.pos[2]]; }
      const F = P.meta.n_frames, ff = clamp(state.u, 0, 1) * (F - 1), fA = clamp(Math.floor(ff), 0, F - 2), frac = ff - fA;
      P.appear = P.loaded ? (state.poster ? 1 : Math.min(1, (state.time - P.t0) / 1.2)) : 0;
      if (i < 12) ground.set([P.pos[0], P.pos[2], P.radius + 0.25, P.appear * (0.35 + 0.65 * state.u)], 20 + i * 4);
      // label
      const tz = P.meta.top ? lerp(P.meta.top[fA], P.meta.top[fA + 1], frac) * P.s : P.worldH * (0.55 + 0.45 * state.u);
      const top = [P.pos[0], tz + 0.1, P.pos[2]];
      const cx = vp[0] * top[0] + vp[4] * top[1] + vp[8] * top[2] + vp[12], cy = vp[1] * top[0] + vp[5] * top[1] + vp[9] * top[2] + vp[13], cw = vp[3] * top[0] + vp[7] * top[1] + vp[11] * top[2] + vp[15];
      const L = P.label;
      if (cw > 0.2 && P.loaded) {
        const x = (cx / cw * 0.5 + 0.5) * canvas.clientWidth, y = (1 - (cy / cw * 0.5 + 0.5)) * canvas.clientHeight;
        L.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) translate(-50%,-100%)`;
        const dim = state.focus >= 0 && state.focus !== i;
        L.style.opacity = (dim ? 0.28 : clamp(1.5 - cw / 26, 0.35, 1)) * P.appear; L.style.zIndex = String(1000 - Math.round(cw * 10));
        const days = P.meta.days, day = lerp(days[fA], days[fA + 1], frac);
        const alive = P.meta.organs.filter((o) => ff >= o.birth - 0.5 && (o.death == null || ff <= o.death + 0.5)).length;
        L.lastChild.textContent = `day ${day.toFixed(1)} · ${alive} organ${alive === 1 ? '' : 's'}`;
        L.classList.toggle('on', state.focus === i);
      } else L.style.opacity = 0;
      if (state.poster && params.get('poster') !== 'labels') L.style.opacity = 0;
    if (!P.loaded) return;
      const hi = state.focus === i ? 1 : 0, dimmed = state.focus >= 0 && state.focus !== i;
      const maxExt = Math.max(...P.meta.bbox_ext);
      for (const [arr, glow] of [[P.uSolid, 0], [P.uGlow, 1]]) {
        arr.set(vp, 0); arr.set(P.model, 16);
        arr.set([P.meta.bbox_min[0], P.meta.bbox_min[1], P.meta.bbox_min[2], frac], 32);
        arr.set([P.meta.bbox_ext[0], P.meta.bbox_ext[1], P.meta.bbox_ext[2], ff], 36);
        arr.set([0.0105 * P.fine * (0.6 + 0.4 * P.appear) * (1 + 0.25 * hi), projPx, w, h], 40);
        arr.set([state.time, state.mode, glow, 0], 44);
        arr.set([hi * 0.25, P.meta.n_interp + 1, 1.1 * dpr, (dimmed ? 0.35 : 1) * P.appear * P.fine * P.fine], 48);
        arr.set([0.45, 0.8, 0.35, P.meta.organs.length], 52);
        arr.set([eye[0], eye[1], eye[2], (P.meta.n_frames - 1) / (maxExt * 0.9)], 56);
        arr.set(P.d.sp.tint, 60); arr.set(P.d.sp.stem, 64);
      }
      draws.push({ gpu: P.gpu, n: P.meta.n_points, fA, fB: fA + 1, uSolid: P.uSolid, uGlow: state.glow ? P.uGlow : null });
    });
    { const f = state.flies, a = f.u; a.fill(0); a.set(vp, 0);
      a.set([1, 0, 0, 0, 0, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, 1], 16); // z-up box → y-up world
      a.set([-7, -7, 0.15, 0], 32); a.set([14, 14, 4.2, 0], 36); a.set([0.011, projPx, w, h], 40);
      a.set([state.time, 0, 1, 1], 44); a.set([0, 1, 1.0 * dpr, 1], 48); a.set([0, 1, 0, 2], 52); a.set([eye[0], eye[1], eye[2], 0], 56);
      a.set([1, 1, 1], 60); a.set([1, 1, 1], 64);
      draws.push({ gpu: f.gpu, n: f.n, fA: 0, fB: 1, uSolid: null, uGlow: a }); }
    if (!be.offscreen) be.frame(w, h, ground, draws);
    if (debugShot && be.readback && state.time > 1 && state.plants.every((p) => p.loaded && p.appear >= 1)) {
      debugShot = false;
      be.readback(w, h, ground, draws).then((img) => { const c2 = document.createElement('canvas'); c2.width = w; c2.height = h;
        c2.getContext('2d').putImageData(img, 0, 0); c2.style.cssText = 'position:fixed;inset:0;width:100%;height:100%'; canvas.replaceWith(c2); let lit = 0; for (let i = 0; i < img.data.length; i += 4) if (img.data[i + 1] > 60) lit++; const el = $('#loading'); el.classList.remove('done'); el.textContent = `readback ${w}x${h} lit=${lit}`; }).catch((e) => { const el = $('#loading'); el.classList.remove('done'); el.textContent = 'readback failed: ' + e.message; });
    }
    $('#clock').textContent = (state.u * 100).toFixed(0).padStart(2, '0') + '%';
    $('#bar').style.setProperty('--p', state.u);
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
  document.body.classList.add('ready');
}

function focusPlant(i) {
  state.lastInput = state.time;
  const card = $('#card');
  if (i < 0 || state.focus === i) { state.focus = -1; Object.assign(state.goal, { dist: 11.5, pitch: 0.36, target: [0, 1.05, 0] }); card.classList.remove('show'); document.body.classList.remove('focused'); return; }
  const P = state.plants[i]; state.focus = i;
  Object.assign(state.goal, { dist: 2.4 + P.worldH * 1.7, pitch: 0.2, target: [P.pos[0], P.worldH * 0.47, P.pos[2]] }); document.body.classList.add('focused');
  const m = P.meta, born = m.organs.filter((o) => o.birth > 0).length, lost = m.organs.filter((o) => o.death != null).length;
  card.innerHTML = `<button class="x" aria-label="Back to the garden">×</button>
    <h3>${P.d.sp.label} <em>${P.d.sp.latin}</em></h3>
    <p class="seq">${m.name}</p>
    <dl><div><dt>scans</dt><dd>${m.scan_days.length} <small>days ${m.scan_days[0]}–${m.scan_days[m.scan_days.length - 1]}</small></dd></div>
    <div><dt>organs</dt><dd>${m.organs.length} <small>1 stem, ${m.organs.length - 1} leaves</small></dd></div>
    <div><dt>topology</dt><dd>${born} emerge${lost ? `, ${lost} shed` : ''}</dd></div>
    <div><dt>points</dt><dd>${m.n_points.toLocaleString('en-US')}</dd></div>
    ${m.cd != null ? `<div><dt>chamfer</dt><dd>${m.cd.toFixed(2)} <small>mm², ${m.cd_n} scan days</small></dd></div>` : ''}</dl>
    <p class="note">Every point is carried from the organ's first scan by Euler steps of the shared velocity field; frames between scan days are the released dense-interpolation script.</p>`;
  card.classList.add('show'); card.querySelector('.x').onclick = () => focusPlant(-1);
}

function bindUI() {
  const touch = () => { state.lastInput = state.time; };
  canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); state.drag = { x: e.clientX, y: e.clientY, moved: 0 }; touch(); });
  canvas.addEventListener('pointermove', (e) => { const d = state.drag; if (!d) return;
    const dx = e.clientX - d.x, dy = e.clientY - d.y; d.x = e.clientX; d.y = e.clientY; d.moved += Math.abs(dx) + Math.abs(dy);
    state.goal.yaw -= dx * 0.006; state.goal.pitch = clamp(state.goal.pitch + dy * 0.004, 0.04, 1.35); touch(); });
  const up = () => { if (state.drag && state.drag.moved < 4 && state.focus >= 0) focusPlant(-1); state.drag = null; };
  canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); state.goal.dist = clamp(state.goal.dist * Math.exp(e.deltaY * 0.0012), 1.6, 22); touch(); }, { passive: false });
  $('#play').onclick = () => { state.playing = !state.playing; if (state.playing && state.u >= 1) { state.u = 0; state.hold = 0; } $('#play').classList.toggle('paused', !state.playing); $('#play').setAttribute('aria-label', state.playing ? 'Pause' : 'Play'); };
  $('#time').addEventListener('input', (e) => { state.u = e.target.value / 1000; state.playing = false; state.hold = 0; $('#play').classList.add('paused'); });
  document.querySelectorAll('#modes button').forEach((b) => { b.onclick = () => { state.mode = +b.dataset.mode; document.querySelectorAll('#modes button').forEach((x) => x.classList.toggle('on', x === b)); }; });
  $('#glow').onclick = () => { state.glow = !state.glow; $('#glow').classList.toggle('on', state.glow); };
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape') focusPlant(-1); if (e.key === ' ' && e.target === document.body) { e.preventDefault(); $('#play').click(); } });
}

main().catch((e) => { console.error(e); const el = $('#loading'); el.textContent = 'Could not start: ' + (e.message || e); el.classList.add('error'); });

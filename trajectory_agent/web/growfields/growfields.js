import {decodeBrowser} from './codec.js';

export const LIMITS = Object.freeze({tracks:20000, positions:2000000, frames:4096, segments:65536, bytes:64*1024*1024, pixels:2000000, fps:30});
const TAU=Math.PI*2;
const clamp=(v,a,b)=>Math.min(b,Math.max(a,v));
const finiteNumber=(...values)=>values.find(v=>typeof v==='number'&&Number.isFinite(v));

export function frameAtTime(times,time) {
  if (!times.length||!Number.isFinite(time)) return 0;
  let a=0,b=times.length;
  while(a<b){const m=(a+b)>>>1;if(times[m]<=time)a=m+1;else b=m;}
  return Math.max(0,Math.min(times.length-1,a-1));
}
export function interpolationEnabled(data,mode='decoded',choice='spline',factor=1) {
  return !!data&&typeof data.sampleAt==='function'&&mode==='decoded'&&choice==='spline'&&factor===1;
}
export function playbackSample(data,time,mode='decoded',choice='spline',factor=1) {
  const lower=frameAtTime(data.times,time),upper=Math.min(data.t-1,lower+1);
  const interpolating=interpolationEnabled(data,mode,choice,factor);
  const continuous=clamp(time,data.times[0],data.times[data.t-1]);
  return {lower,upper,time:interpolating?continuous:data.times[lower],interpolating,
    between:interpolating&&upper>lower&&continuous>data.times[lower]};
}
export function canConnectInterpolatedTrail(data,currentValid,row,frame,time) {
  return frame>=0&&frame<data.t-1&&time>data.times[frame]&&data.valid[row*data.t+frame]===1&&data.valid[row*data.t+frame+1]===1&&currentValid[row]===1;
}
export function selectTrackIndices(count,cap) {
  if(!Number.isSafeInteger(count)||count<1||!Number.isSafeInteger(cap)||cap<1||cap>LIMITS.tracks)throw new Error('Invalid point display limit.');
  const n=Math.min(count,cap),out=new Uint32Array(n);
  if(n===1){out[0]=Math.floor(count/2);return out;}
  for(let i=0;i<n;i++)out[i]=Math.floor(i*(count-1)/(n-1));
  return out;
}
export function organColor(id) {
  const colors=[[.48,.66,.35],[.74,.84,.42],[.35,.68,.40],[.78,.76,.34],[.36,.72,.57],[.85,.62,.33],[.39,.66,.69],[.69,.77,.51],[.66,.59,.35],[.51,.76,.59]];
  const n=((Math.trunc(id)%colors.length)+colors.length)%colors.length;
  return colors[n].slice();
}
export function errorColor(error,budget) {
  const f=budget>0?clamp(error/budget,0,1):0;
  const a=f<.5?[.39,.74,.40]:[.95,.75,.28],b=f<.5?[.95,.75,.28]:[.91,.30,.20],u=f<.5?f*2:(f-.5)*2;
  return a.map((v,i)=>v+(b[i]-v)*u);
}
export function formatBytes(value) {
  if(!Number.isFinite(value)||value<0)return '—';
  const units=['B','KiB','MiB','GiB','TiB'];let i=0;
  while(value>=1024&&i<units.length-1){value/=1024;i++;}
  return `${value.toLocaleString(undefined,{maximumFractionDigits:i?2:0})} ${units[i]}`;
}
export function prepareDataset(input) {
  if(!input||!Array.isArray(input.shape)||input.shape.length!==3)throw new Error('A trajectory bundle needs a three-dimensional shape.');
  const [m,t,d]=input.shape;
  if(!Number.isSafeInteger(m)||m<1||!Number.isSafeInteger(t)||t<1||t>LIMITS.frames||d!==3||m*t>LIMITS.positions)throw new Error('The display bundle exceeds the bounded 3D preview shape.');
  if(!(input.positions instanceof Float32Array)||input.positions.length!==m*t*d||!(input.valid instanceof Uint8Array)||input.valid.length!==m*t||!(input.times instanceof Float64Array)||input.times.length!==t)throw new Error('Trajectory arrays disagree with their declared shape.');
  if(input.positions.byteLength>LIMITS.bytes)throw new Error('Position display buffer exceeds 64 MiB.');
  for(let k=0;k<t;k++)if(!Number.isFinite(input.times[k])||(k&&input.times[k]<=input.times[k-1]))throw new Error('Original sample times must be finite and strictly increasing.');
  for(let k=0;k<m*t;k++){
    if(input.valid[k]>1)throw new Error('Invalid visibility mask.');
    if(input.valid[k])for(let q=0;q<3;q++)if(!Number.isFinite(input.positions[k*3+q]))throw new Error('Visible positions must be finite.');
  }
  const organIds=input.organIds instanceof Int32Array?input.organIds:new Int32Array(m);
  if(organIds.length!==m)throw new Error('Organ labels disagree with the trajectory rows.');
  const supplied=input.metadata?.original_ids;
  if(supplied!==undefined&&(!Array.isArray(supplied)||supplied.length!==m||new Set(supplied).size!==m||supplied.some(x=>!Number.isSafeInteger(x)||x<0)))throw new Error('Invalid original point identities.');
  return {...input,m,t,d,organIds,ids:supplied||Array.from({length:m},(_,i)=>i),metadata:input.metadata||{}};
}
export function previewBounds(data) {
  const min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];let count=0;
  for(let k=0;k<data.m*data.t;k++)if(data.valid[k]){count++;for(let q=0;q<3;q++){const v=data.positions[k*3+q];min[q]=Math.min(min[q],v);max[q]=Math.max(max[q],v);}}
  if(!count)return {center:[0,0,0],radius:1,empty:true};
  const center=min.map((v,q)=>v/2+max[q]/2),extent=Math.max(...max.map((v,q)=>v-min[q]));
  return {center,radius:Math.max(extent*.58,1e-8),empty:false};
}
export function compareDatasets(raw,decoded) {
  if(raw.m!==decoded.m||raw.t!==decoded.t||raw.d!==decoded.d)throw new Error('Reference and decoded trajectory shapes differ.');
  for(let t=0;t<raw.t;t++)if(raw.times[t]!==decoded.times[t])throw new Error('Reference timestamps differ from the encoded sample times.');
  let max=0,squared=0,count=0;
  for(let i=0;i<raw.m;i++)if(raw.ids[i]!==decoded.ids[i])throw new Error('Reference point identities differ from decoded rows.');
  for(let k=0;k<raw.m*raw.t;k++){
    if(raw.valid[k]!==decoded.valid[k])throw new Error('Reference and decoded visibility masks differ.');
    if(!raw.valid[k])continue;
    const e=Math.hypot(raw.positions[k*3]-decoded.positions[k*3],raw.positions[k*3+1]-decoded.positions[k*3+1],raw.positions[k*3+2]-decoded.positions[k*3+2]);
    max=Math.max(max,e);squared+=e*e;count++;
  }
  return {max,rms:count?Math.sqrt(squared/count):0,count};
}
export function multiply4(a,b) {
  const out=new Float32Array(16);
  for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)out[c*4+r]+=a[k*4+r]*b[c*4+k];
  return out;
}
export function perspective(fov,aspect,near,far) {
  const f=1/Math.tan(fov/2),nf=1/(near-far);
  return new Float32Array([f/aspect,0,0,0,0,f,0,0,0,0,(far+near)*nf,-1,0,0,2*far*near*nf,0]);
}
export function lookAt(eye,target) {
  let z=eye.map((v,i)=>v-target[i]),n=Math.hypot(...z);z=z.map(v=>v/n);
  let x=[z[2],0,-z[0]];n=Math.hypot(...x);if(n<1e-8)x=[1,0,0];else x=x.map(v=>v/n);
  const y=[z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]];
  return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-x.reduce((s,v,i)=>s+v*eye[i],0),-y.reduce((s,v,i)=>s+v*eye[i],0),-z.reduce((s,v,i)=>s+v*eye[i],0),1]);
}

const VERTEX=`#version 300 es
precision highp float;
layout(location=0) in vec3 aPosition;
layout(location=1) in vec4 aColor;
uniform mat4 uMVP;
uniform mat3 uBasis;
uniform vec3 uCenter;
uniform float uScale;
uniform float uDirect;
uniform float uPointSize;
out vec4 vColor;
void main(){vec3 p=mix(uBasis*(aPosition-uCenter)*uScale,aPosition,uDirect);gl_Position=uMVP*vec4(p,1.0);gl_PointSize=uPointSize;vColor=aColor;}`;
const FRAGMENT=`#version 300 es
precision highp float;
in vec4 vColor;
uniform bool uPoints;
out vec4 outColor;
void main(){float alpha=vColor.a;if(uPoints){float r=length(gl_PointCoord*2.0-1.0);if(r>1.0)discard;alpha*=1.0-smoothstep(0.60,1.0,r);}outColor=vec4(vColor.rgb,alpha);}`;

function makeRenderer(canvas) {
  const gl=canvas.getContext('webgl2',{alpha:false,antialias:true,depth:true,stencil:false,preserveDrawingBuffer:false,powerPreference:'low-power'});
  if(!gl)throw new Error('WebGL2 is unavailable. Enable WebGL or open this demo in a browser with WebGL2 support.');
  function shader(kind,source){const s=gl.createShader(kind);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw new Error('WebGL shader: '+gl.getShaderInfoLog(s));return s;}
  const program=gl.createProgram(),vs=shader(gl.VERTEX_SHADER,VERTEX),fs=shader(gl.FRAGMENT_SHADER,FRAGMENT);
  gl.attachShader(program,vs);gl.attachShader(program,fs);gl.linkProgram(program);gl.deleteShader(vs);gl.deleteShader(fs);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw new Error('WebGL program: '+gl.getProgramInfoLog(program));
  const uniforms=Object.fromEntries(['uMVP','uBasis','uCenter','uScale','uDirect','uPointSize','uPoints'].map(n=>[n,gl.getUniformLocation(program,n)]));
  function buffer(bytes,usage){const vao=gl.createVertexArray(),vbo=gl.createBuffer();gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,vbo);gl.bufferData(gl.ARRAY_BUFFER,bytes,usage);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,3,gl.FLOAT,false,28,0);gl.enableVertexAttribArray(1);gl.vertexAttribPointer(1,4,gl.FLOAT,false,28,12);return {vao,vbo};}
  const pointBuffer=buffer(LIMITS.tracks*7*4,gl.DYNAMIC_DRAW),lineBuffer=buffer(LIMITS.segments*2*7*4,gl.DYNAMIC_DRAW),gridBuffer=buffer(1024*4,gl.STATIC_DRAW);
  const grid=[];const add=(x,y,z,a)=>grid.push(x,y,z,.48,.65,.43,a);
  for(let i=-5;i<=5;i++){const a=i/5;add(-1,-.93,a,.13);add(1,-.93,a,.13);add(a,-.93,-1,.13);add(a,-.93,1,.13);}
  gl.bindBuffer(gl.ARRAY_BUFFER,gridBuffer.vbo);gl.bufferSubData(gl.ARRAY_BUFFER,0,new Float32Array(grid));
  canvas.dataset.renderer='webgl2';canvas.dataset.gpuAttributeBytes=String((LIMITS.tracks+LIMITS.segments*2)*28+4096);
  gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LEQUAL);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
  return {gl,begin(camera,bounds,basis,pointSize){gl.viewport(0,0,canvas.width,canvas.height);gl.clearColor(.036,.086,.055,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.useProgram(program);const distance=3.1/camera.zoom,cp=Math.cos(camera.pitch),eye=[camera.target[0]+Math.sin(camera.yaw)*cp*distance,camera.target[1]+Math.sin(camera.pitch)*distance,camera.target[2]+Math.cos(camera.yaw)*cp*distance];gl.uniformMatrix4fv(uniforms.uMVP,false,multiply4(perspective(.72,canvas.width/canvas.height,.02,50),lookAt(eye,camera.target)));gl.uniformMatrix3fv(uniforms.uBasis,false,basis);gl.uniform3fv(uniforms.uCenter,bounds.center);gl.uniform1f(uniforms.uScale,1/bounds.radius);gl.uniform1f(uniforms.uPointSize,pointSize);gl.uniform1f(uniforms.uDirect,0);},grid(){gl.uniform1f(uniforms.uDirect,1);gl.uniform1i(uniforms.uPoints,0);gl.bindVertexArray(gridBuffer.vao);gl.depthMask(false);gl.drawArrays(gl.LINES,0,grid.length/7);gl.depthMask(true);gl.uniform1f(uniforms.uDirect,0);},draw(values,count,points){const b=points?pointBuffer:lineBuffer;gl.bindVertexArray(b.vao);gl.bindBuffer(gl.ARRAY_BUFFER,b.vbo);gl.bufferSubData(gl.ARRAY_BUFFER,0,values.subarray(0,count*7));gl.uniform1i(uniforms.uPoints,points?1:0);gl.depthMask(points);gl.drawArrays(points?gl.POINTS:gl.LINES,0,count);gl.depthMask(true);},destroy(){gl.deleteProgram(program);for(const b of [pointBuffer,lineBuffer,gridBuffer]){gl.deleteBuffer(b.vbo);gl.deleteVertexArray(b.vao);}}};
}

async function readBounded(response,limit=LIMITS.bytes) {
  if(!response.ok)throw new Error(`Bundle request failed (${response.status}).`);
  const declared=Number(response.headers.get('content-length'));if(declared>limit)throw new Error('Bundle exceeds the display download limit.');
  if(!response.body)return response.arrayBuffer();
  const reader=response.body.getReader(),chunks=[];let total=0;
  try{while(true){const {value,done}=await reader.read();if(done)break;total+=value.byteLength;if(total>limit){await reader.cancel();throw new Error('Bundle exceeds the display download limit.');}chunks.push(value);}}
  finally{reader.releaseLock();}
  const all=new Uint8Array(total);let at=0;for(const c of chunks){all.set(c,at);at+=c.length;}return all.buffer;
}
export function embeddedBytes(text) {
  if(typeof text!=='string'||text.length>Math.ceil(LIMITS.bytes*4/3)+1024)throw new Error('Embedded bundle exceeds the display limit.');
  const clean=text.replace(/\s/g,'');if(!/^[A-Za-z0-9+/]*={0,2}$/.test(clean))throw new Error('Invalid embedded bundle encoding.');
  let binary;try{binary=atob(clean);}catch{throw new Error('Invalid embedded bundle encoding.');}
  if(binary.length>LIMITS.bytes)throw new Error('Embedded bundle exceeds the display limit.');
  return Uint8Array.from(binary,c=>c.charCodeAt(0)).buffer;
}

function start() {
  const $=id=>document.getElementById(id),ids=['interpolation','spline-note','scene','canvas-wrap','empty','loading','engine','play','time','speed','loop','trail','trail-value','point-size','point-size-value','point-cap','show-grid','show-trails','reset','error-scale','time-label','frame-label','time-start','time-end','render-info','cycle-note','status','source-status','sequence-name','source-description','view-title','view-tag','codec-name','mode-note','organ-legend','raw-bytes','native-bytes','browser-bytes','raw-detail','ratio','download-detail','max-error','rms-error','epsilon','coverage','measurement-note','measurement-badge','provenance-note','resource-note','bundle-file'];
  const e=Object.fromEntries(ids.map(id=>[id,$(id)])),canvas=e.scene;
  const pointValues=new Float32Array(LIMITS.tracks*7),lineValues=new Float32Array(LIMITS.segments*2*7);
  const state={data:null,raw:null,comparison:null,report:{},frame:0,clock:0,interpolating:false,currentPositions:null,currentValid:null,sample:null,playing:false,playRaf:0,lastTick:0,lastDraw:0,queued:false,mode:'decoded',indices:new Uint32Array(),bounds:{center:[0,0,0],radius:1},basis:new Float32Array([1,0,0,0,0,-1,0,1,0]),camera:{yaw:-.52,pitch:.15,zoom:1,target:[0,0,0]},ratio:1,pointer:null,request:null,loadId:0,lost:false};
  let renderer;
  const number=n=>Number.isFinite(n)?n.toLocaleString(undefined,{maximumSignificantDigits:5}):'—';
  const unit=()=>state.report.coordinate_unit||state.report.units||state.data?.metadata.coordinate_unit||'source units';
  const timeUnit=()=>state.report.time_unit||state.data?.metadata.time_unit||'source time';
  const status=(text,error=false)=>{e.status.textContent=text;e.status.classList.toggle('error',error);};
  function schedule(){if(state.queued)return;state.queued=true;requestAnimationFrame(()=>{state.queued=false;draw();});}
  function resize(){const rect=canvas.getBoundingClientRect(),r=Math.min(window.devicePixelRatio||1,2,Math.sqrt(LIMITS.pixels/Math.max(1,rect.width*rect.height)));state.ratio=r;canvas.width=Math.max(1,Math.round(rect.width*r));canvas.height=Math.max(1,Math.round(rect.height*r));schedule();}
  function setPlaying(value){state.playing=!!value&&!!state.data&&!state.lost;e.play.textContent=state.playing?'Ⅱ':'▶';e.play.setAttribute('aria-label',state.playing?'Pause growth':'Play growth');if(state.playRaf)cancelAnimationFrame(state.playRaf);state.playRaf=0;state.lastTick=0;if(state.playing)state.playRaf=requestAnimationFrame(tick);}
  function refreshPlayback() {
    if(!state.data)return;
    const sample=playbackSample(state.data,state.clock,state.mode,e.interpolation.value,Number(e['error-scale'].value));
    state.frame=sample.lower;state.interpolating=sample.interpolating;state.sample=null;
    if(sample.interpolating){state.sample=state.data.sampleAt(sample.time,state.currentPositions,state.currentValid)||{positions:state.currentPositions,valid:state.currentValid};}
    e.time.value=String(state.frame);e['time-label'].textContent=`${number(sample.time)} ${timeUnit()}`;
    e['frame-label'].textContent=sample.between?`Between samples ${sample.lower+1}–${sample.upper+1} / ${state.data.t}`:`Sample ${sample.lower+1} / ${state.data.t}`;
  }
  function setFrame(frame,clock=true){if(!state.data)return;if(clock)state.clock=state.data.times[clamp(Math.round(frame),0,state.data.t-1)];refreshPlayback();schedule();}
  function tick(now){state.playRaf=0;if(!state.playing||!state.data)return;if(!state.lastTick)state.lastTick=now;const dt=Math.min(.2,(now-state.lastTick)/1000);state.lastTick=now;const d=state.data,span=d.times[d.t-1]-d.times[0];state.clock+=dt*span/12*Number(e.speed.value);if(state.clock>d.times[d.t-1]){if(e.loop.checked&&span>0)state.clock=d.times[0]+(state.clock-d.times[0])%span;else{setFrame(d.t-1);setPlaying(false);return;}}if(now-state.lastDraw>=1000/LIMITS.fps){state.lastDraw=now;const frame=frameAtTime(d.times,state.clock);if(frame!==state.frame||interpolationEnabled(d,state.mode,e.interpolation.value,Number(e['error-scale'].value)))setFrame(frame,false);}if(state.playing)state.playRaf=requestAnimationFrame(tick);}
  function reset(){state.camera={yaw:-.52,pitch:.15,zoom:1,target:[0,0,0]};schedule();}
  function color(i,k){if(state.mode==='error'&&state.raw){const a=state.raw.positions,b=state.data.positions,at=k*3,err=Math.hypot(a[at]-b[at],a[at+1]-b[at+1],a[at+2]-b[at+2]);return errorColor(err,finiteNumber(state.report.metrics?.epsilon,state.report.epsilon,state.comparison?.max)||1);}return organColor(state.data.organIds[i]);}
  function put(target,at,data,i,t,c,alpha,decoded=true){const k=(i*data.t+t)*3;let x=data.positions[k],y=data.positions[k+1],z=data.positions[k+2];const factor=Number(e['error-scale'].value);if(decoded&&state.raw&&factor!==1){x=state.raw.positions[k]+(x-state.raw.positions[k])*factor;y=state.raw.positions[k+1]+(y-state.raw.positions[k+1])*factor;z=state.raw.positions[k+2]+(z-state.raw.positions[k+2])*factor;}target[at]=x;target[at+1]=y;target[at+2]=z;target[at+3]=c[0];target[at+4]=c[1];target[at+5]=c[2];target[at+6]=alpha;}
  function putCurrent(target,at,i,c,alpha){const p=state.sample.positions,k=i*3;target[at]=p[k];target[at+1]=p[k+1];target[at+2]=p[k+2];target[at+3]=c[0];target[at+4]=c[1];target[at+5]=c[2];target[at+6]=alpha;}
  function drawPoints(data,raw=false,gray=false){let n=0;const smooth=state.interpolating&&!raw&&state.sample;for(const i of state.indices){const k=i*data.t+state.frame;if(smooth?!state.sample.valid[i]:!data.valid[k])continue;const c=gray?[.71,.75,.69]:color(i,k);if(smooth)putCurrent(pointValues,n*7,i,c,.96);else put(pointValues,n*7,data,i,state.frame,c,gray?.35:.96,!raw);n++;}renderer.draw(pointValues,n,true);return n;}
  function draw(){
    if(!renderer||state.lost)return;
    renderer.begin(state.camera,state.bounds,state.basis,Number(e['point-size'].value)*2*state.ratio);if(e['show-grid'].checked)renderer.grid();
    const d=state.mode==='raw'?state.raw:state.data;if(!d)return;
    let segmentCount=0;const history=Math.min(Number(e.trail.value),state.frame);
    const dynamicTip=!!(state.interpolating&&state.sample&&state.frame<d.t-1&&state.clock>d.times[state.frame]&&Number(e.trail.value)>0);
    const stride=Math.max(1,Math.ceil(state.indices.length*(history+(dynamicTip?1:0))/LIMITS.segments));
    if(e['show-trails'].checked&&(history||dynamicTip)){
      for(let q=0;q<state.indices.length;q+=stride){
        const i=state.indices[q],c=organColor(d.organIds[i]);
        for(let t=state.frame-history+1;t<=state.frame;t++){
          const k=i*d.t+t;if(!d.valid[k-1]||!d.valid[k])continue;if(segmentCount>=LIMITS.segments)break;
          const alpha=.06+.23*(t-(state.frame-history))/Math.max(1,history);
          put(lineValues,segmentCount*14,d,i,t-1,c,alpha,state.mode!=='raw');put(lineValues,segmentCount*14+7,d,i,t,c,alpha,state.mode!=='raw');segmentCount++;
        }
        if(dynamicTip&&segmentCount<LIMITS.segments&&canConnectInterpolatedTrail(d,state.sample.valid,i,state.frame,state.clock)){
          put(lineValues,segmentCount*14,d,i,state.frame,c,.32,true);putCurrent(lineValues,segmentCount*14+7,i,c,.32);segmentCount++;
        }
      }
      if(segmentCount)renderer.draw(lineValues,segmentCount*2,false);
    }
    if(state.mode==='overlay'&&state.raw)drawPoints(state.raw,true,true);
    const points=drawPoints(d,state.mode==='raw');
    e['render-info'].textContent=`${points.toLocaleString()} visible / ${state.indices.length.toLocaleString()} displayed · ${segmentCount.toLocaleString()} trail segments${stride>1?` · trails on 1/${stride} rows`:''}${state.interpolating?' · continuous playback':''}`;
    canvas.dataset.frame=String(state.frame);canvas.dataset.sampleTime=String(state.interpolating?state.clock:d.times[state.frame]);canvas.dataset.interpolation=state.interpolating?(state.sample.mode||'stored-curves'):'baked-samples';canvas.dataset.visiblePoints=String(points);canvas.dataset.trailSegments=String(segmentCount);
  }
  function updateMode(){for(const b of document.querySelectorAll('[data-mode]')){const active=b.dataset.mode===state.mode;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));}e['error-scale'].disabled=!state.raw||state.mode==='raw';const factor=Number(e['error-scale'].value);e['view-tag'].textContent=state.mode.toUpperCase()+(factor>1&&state.mode!=='raw'?` · OFFSETS ×${factor}`:'');e['mode-note'].textContent=state.mode==='raw'?'Original baked reference positions. Reference data are a separate comparison download.':state.mode==='overlay'?'Grey points are the original bake; coloured points and trails are reconstructed. Reported errors remain at actual scale.':state.mode==='error'?'Point colours show the actual positional difference relative to ε: green → amber → red. Magnification changes geometry only.':'Positions are reconstructed in the browser from compressed trajectory records. Organ colours preserve their source labels.';
    const sampler=typeof state.data?.sampleAt==='function',factorNow=Number(e['error-scale'].value);
    e.interpolation.disabled=!sampler||state.mode!=='decoded'||factorNow!==1;
    e['spline-note'].textContent=!sampler?'This bundle supports baked-sample playback only.':state.mode!=='decoded'||factorNow!==1?'Comparison views use baked samples; their error values remain unchanged.':e.interpolation.value==='spline'?'Stored-curve playback; accuracy is audited at baked samples. Gaps and organ births are respected.':'Baked-sample playback. Choose stored curves for smooth slow motion.';
    if(state.data)refreshPlayback();
    const kind=state.sample?.mode;
    e.interpolation.options[0].textContent=kind==='linear'?'Linear playback':kind==='mixed'?'Stored curves':'Stored spline';
    if(state.interpolating)e['spline-note'].textContent=(kind==='linear'?'Linear playback between baked samples.':kind==='mixed'?'Stored splines with linear fallback for other records.':'Stored spline playback.')+' Accuracy is audited at baked samples; gaps and organ births are respected.';
    schedule();}
  function fillMetrics(){const r=state.report,m=r.metrics||r,meta=state.data.metadata||{},rawBytes=finiteNumber(m.raw_bytes,m.raw_total_bytes,m.raw_storage_bytes,r.raw_bytes),nativeBytes=finiteNumber(m.native_bytes,m.compressed_bytes,m.archive_bytes,r.native_bytes),browserBytes=finiteNumber(m.browser_bytes,m.browser_bundle_bytes,r.browser_bytes,state.data.compressedBytes),referenceBytes=finiteNumber(m.reference_bytes,r.reference_bytes),epsilon=finiteNumber(m.epsilon,r.epsilon,meta.epsilon),max=finiteNumber(m.max_error,m.maximum_error,r.max_error,state.comparison?.max),rms=finiteNumber(m.rms_error,r.rms_error,state.comparison?.rms);e['raw-bytes'].textContent=formatBytes(rawBytes);e['native-bytes'].textContent=formatBytes(nativeBytes);e['browser-bytes'].textContent=formatBytes(browserBytes);e.ratio.textContent=rawBytes&&nativeBytes?`${number(rawBytes/nativeBytes)}× smaller · full native packet cost`:'Native archive size includes headers and metadata';e['download-detail'].textContent=referenceBytes!==undefined?`Optional reference: +${formatBytes(referenceBytes)}`:'Reference comparison payload is separate';e['max-error'].textContent=max!==undefined?`${number(max)} ${unit()}`:'—';e['rms-error'].textContent=rms!==undefined?`${number(rms)} ${unit()}`:'—';e.epsilon.textContent=epsilon!==undefined?`${number(epsilon)} ${unit()}`:'—';const coverage=m.coverage||r.coverage;if(m.full_coverage===true||r.full_coverage===true)e.coverage.textContent='100% / 100%';else if(coverage&&typeof coverage==='object')e.coverage.textContent=`${number(coverage.track_coverage*100)}% / ${number(coverage.sample_coverage*100)}%`;else e.coverage.textContent='See benchmark record';const methods=state.data.packetMethods||[];e['codec-name'].textContent=r.encoder||m.method||r.selected_method||(methods.length?[...new Set(methods)].join(' + '):'COMPRESSED');e['measurement-badge'].textContent=m.audit_passed===true||m.verified===true?'AUDITED BAKE':'REPORTED MEASUREMENTS';e['measurement-note'].textContent=r.measurement_note||'Native storage and browser transport are counted separately. Comparison playback may load the original reference as well. Position errors apply at the baked sample times; any displayed preview subset is identified above.';}
  function apply(decoded,raw,report={}){const data=prepareDataset(decoded),reference=raw?prepareDataset(raw):null,comparison=reference?compareDatasets(reference,data):null;setPlaying(false);state.data=data;state.raw=reference;state.comparison=comparison;state.report=report;state.clock=data.times[0];state.currentPositions=new Float32Array(data.m*3);state.currentValid=new Uint8Array(data.m);e['error-scale'].value='1';e.interpolation.value=typeof data.sampleAt==='function'?'spline':'samples';state.indices=selectTrackIndices(data.m,Number(e['point-cap'].value));state.bounds=previewBounds(reference||data);state.mode='decoded';const up=String(report.up_axis||data.metadata.up_axis||'z').toLowerCase();state.basis=up==='y'?new Float32Array([1,0,0,0,1,0,0,0,1]):up==='x'?new Float32Array([0,1,0,-1,0,0,0,0,1]):new Float32Array([1,0,0,0,0,-1,0,1,0]);e.play.disabled=data.t<2;e.time.disabled=false;e.time.max=String(data.t-1);e['empty'].hidden=true;e['sequence-name'].textContent=report.sequence_name||report.name||data.metadata.sequence_name||'Baked plant trajectories';e['view-title'].textContent=report.view_title||e['sequence-name'].textContent;e['source-status'].textContent=report.training_status||report.provenance?.training_status||data.metadata.training_status||'Baked trajectories · inspect provenance';e['source-description'].textContent=report.description||`${data.m.toLocaleString()} original point rows × ${data.t} baked sample times. Display uses ${state.indices.length.toLocaleString()} complete rows.`;if(report.provenance_note)e['provenance-note'].textContent=report.provenance_note;else if(report.provenance?.description)e['provenance-note'].textContent=report.provenance.description;e['time-start'].textContent=`${number(data.times[0])} ${timeUnit()}`;e['time-end'].textContent=`${number(data.times[data.t-1])} ${timeUnit()}`;for(const b of document.querySelectorAll('[data-mode]'))b.disabled=b.dataset.mode!=='decoded'&&!reference;e['organ-legend'].replaceChildren();const organs=[...new Set(data.organIds)].sort((a,b)=>a-b);for(const id of organs.slice(0,32)){const item=document.createElement('span');item.className='organ-item';const dot=document.createElement('i');dot.style.background=`rgb(${organColor(id).map(v=>Math.round(v*255)).join(',')})`;const label=document.createElement('span');label.textContent=report.organ_names?.[id]||`Organ ${id}`;item.append(dot,label);e['organ-legend'].append(item);}if(organs.length>32){const note=document.createElement('span');note.textContent=`+${organs.length-32} organs`;e['organ-legend'].append(note);}fillMetrics();updateMode();reset();setFrame(0);status(`${state.indices.length.toLocaleString()} / ${data.m.toLocaleString()} point rows displayed; original times and visibility retained.${reference?' Original-reference comparison loaded.':' Compressed-only playback.'}`);}
  async function loadFromPage(){const id=++state.loadId;state.request?.abort();state.request=new AbortController();e.loading.hidden=false;try{let report=window.GROWFIELDS_REPORT||{};const node=$('growfields-report');if(node){report=JSON.parse(node.textContent);if(!report||typeof report!=='object'||Array.isArray(report))throw new Error('Invalid study manifest.');}const main=$('growfields-data'),ref=$('growfields-reference');let compressed,raw=null;if(typeof window.loadGrowFieldsData==='function'){const custom=await window.loadGrowFieldsData(report);compressed=custom.decoded||custom;raw=custom.raw||null;}else{const data=main?embeddedBytes(main.textContent):await readBounded(await fetch('./growth.btrj',{signal:state.request.signal}));compressed=await decodeBrowser(data);if(ref)raw=await decodeBrowser(embeddedBytes(ref.textContent));else if(report.reference_url){const url=new URL(report.reference_url,location.href);if(url.origin!==location.origin)throw new Error('Reference bundle must be same-origin.');raw=await decodeBrowser(await readBounded(await fetch(url,{signal:state.request.signal})));}}if(id!==state.loadId)return;apply(compressed,raw,report);}catch(error){if(error.name!=='AbortError'&&id===state.loadId){status(error.message,true);e['source-status'].textContent='No verified bake loaded';}}finally{if(id===state.loadId)e.loading.hidden=true;}}
  try{renderer=makeRenderer(canvas);}catch(error){e.engine.textContent='WEBGL2 UNAVAILABLE';status(error.message,true);e.empty.querySelector('h3').textContent='WebGL2 is unavailable';e.empty.querySelector('p').textContent=error.message;return;}
  e.interpolation.addEventListener('change',()=>{refreshPlayback();updateMode();});e.play.addEventListener('click',()=>setPlaying(!state.playing));e.time.addEventListener('input',()=>{setPlaying(false);setFrame(Number(e.time.value));});e['point-cap'].addEventListener('change',()=>{if(state.data)state.indices=selectTrackIndices(state.data.m,Number(e['point-cap'].value));schedule();});e.trail.addEventListener('input',()=>{e['trail-value'].textContent=`${e.trail.value} samples`;schedule();});e['point-size'].addEventListener('input',()=>{e['point-size-value'].textContent=`${e['point-size'].value} px`;schedule();});for(const id of ['show-grid','show-trails'])e[id].addEventListener('change',schedule);e.reset.addEventListener('click',reset);e['error-scale'].addEventListener('change',updateMode);for(const b of document.querySelectorAll('[data-mode]'))b.addEventListener('click',()=>{if(b.disabled)return;state.mode=b.dataset.mode;updateMode();});
  e['bundle-file'].addEventListener('change',async()=>{const file=e['bundle-file'].files[0];if(!file)return;const id=++state.loadId;state.request?.abort();setPlaying(false);e.loading.hidden=false;try{if(file.size>LIMITS.bytes)throw new Error('Browser bundle exceeds the 64 MiB display limit.');const d=await decodeBrowser(await file.arrayBuffer());if(id===state.loadId)apply(d,null,{name:file.name,description:'User-supplied compressed trajectory bundle. Source provenance is provided by its metadata.',...d.metadata});}catch(error){if(id===state.loadId)status(error.message,true);}finally{if(id===state.loadId)e.loading.hidden=true;e['bundle-file'].value='';}});
  canvas.addEventListener('pointerdown',event=>{state.pointer={id:event.pointerId,x:event.clientX,y:event.clientY,pan:event.shiftKey||event.button===2};canvas.setPointerCapture(event.pointerId);canvas.focus();});canvas.addEventListener('pointermove',event=>{const p=state.pointer;if(!p||p.id!==event.pointerId)return;const dx=event.clientX-p.x,dy=event.clientY-p.y;p.x=event.clientX;p.y=event.clientY;if(p.pan||event.shiftKey){const scale=2/Math.max(1,canvas.clientHeight)/state.camera.zoom,yaw=state.camera.yaw,pitch=state.camera.pitch,right=[Math.cos(yaw),0,-Math.sin(yaw)],up=[-Math.sin(yaw)*Math.sin(pitch),Math.cos(pitch),-Math.cos(yaw)*Math.sin(pitch)];for(let i=0;i<3;i++)state.camera.target[i]+=(-right[i]*dx+up[i]*dy)*scale;}else{state.camera.yaw+=dx*.007;state.camera.pitch=clamp(state.camera.pitch+dy*.007,-1.45,1.45);}schedule();});for(const name of ['pointerup','pointercancel','lostpointercapture'])canvas.addEventListener(name,()=>{state.pointer=null;});canvas.addEventListener('contextmenu',event=>event.preventDefault());canvas.addEventListener('wheel',event=>{event.preventDefault();state.camera.zoom=clamp(state.camera.zoom*Math.exp(-event.deltaY*.001),.25,6);schedule();},{passive:false});canvas.addEventListener('dblclick',reset);canvas.addEventListener('keydown',event=>{if(event.code==='Space'){event.preventDefault();setPlaying(!state.playing);}if(event.code==='ArrowRight'||event.code==='ArrowLeft'){event.preventDefault();setPlaying(false);setFrame(state.frame+(event.code==='ArrowRight'?1:-1));}if(event.code==='KeyR')reset();});document.addEventListener('visibilitychange',()=>{if(document.hidden)setPlaying(false);});canvas.addEventListener('webglcontextlost',event=>{event.preventDefault();state.lost=true;setPlaying(false);status('WebGL context was lost; waiting for browser recovery.',true);});canvas.addEventListener('webglcontextrestored',()=>{try{renderer=makeRenderer(canvas);state.lost=false;resize();status('WebGL context restored.');}catch(error){status(error.message,true);}});new ResizeObserver(resize).observe(e['canvas-wrap']);resize();loadFromPage();
}
if(typeof document!=='undefined')start();

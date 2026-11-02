import {LIMITS,decodeMeshView,embeddedBytes,frameAtTime,samplePositions,computeNormals,auditPreview,meshBounds,errorColor} from './codec.js';

const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
export function formatBytes(value){if(!Number.isFinite(value)||value<0)return'—';const units=['B','KiB','MiB','GiB'];let i=0;while(value>=1024&&i<3){value/=1024;i++;}return`${value.toLocaleString(undefined,{maximumFractionDigits:i?2:0})} ${units[i]}`;}
export function multiply4(a,b){const out=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)for(let k=0;k<4;k++)out[c*4+r]+=a[k*4+r]*b[c*4+k];return out;}
export function perspective(fov,aspect,near,far){const f=1/Math.tan(fov/2),nf=1/(near-far);return new Float32Array([f/aspect,0,0,0,0,f,0,0,0,0,(far+near)*nf,-1,0,0,2*far*near*nf,0]);}
export function lookAt(eye,target,up){
  const normalize=a=>{const m=Math.hypot(...a);return a.map(v=>v/m);},cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
  const z=normalize(eye.map((v,i)=>v-target[i])),x=normalize(cross(up,z)),y=cross(z,x),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,eye),-dot(y,eye),-dot(z,eye),1]);
}
export function playbackFrame(data,time,mode,linear){
  const lower=frameAtTime(data.times,time);
  const smooth=mode==='decoded'&&linear;
  return{lower,time:smooth?clamp(time,data.times[0],data.times[data.t-1]):data.times[lower],linear:smooth,comparison:mode!=='decoded'||!linear};
}

const VERTEX=`#version 300 es
precision highp float;
in vec3 position;in vec3 normal;in vec3 color;
uniform mat4 mvp;uniform mat4 view;uniform vec3 center;uniform float radius;uniform bool zUp;
out vec3 vNormal;out vec3 vColor;
void main(){vec3 p=(position-center)/radius,n=normal;if(zUp){p=vec3(p.x,p.z,-p.y);n=vec3(n.x,n.z,-n.y);}gl_Position=mvp*vec4(p,1.0);vNormal=mat3(view)*n;vColor=color;}`;
const FRAGMENT=`#version 300 es
precision highp float;
in vec3 vNormal;in vec3 vColor;uniform bool linePass;uniform vec4 tint;
out vec4 outputColor;
void main(){if(linePass){outputColor=tint;return;}vec3 n=normalize(vNormal);if(!gl_FrontFacing)n=-n;float diffuse=max(dot(n,normalize(vec3(-.35,.8,1.3))),0.0);float rim=pow(1.0-abs(n.z),2.0);vec3 c=vColor*(.52+.48*diffuse)+vec3(.04,.06,.07)*rim;outputColor=vec4(c,1.0);}`;

function createRenderer(canvas){
  const gl=canvas.getContext('webgl2',{antialias:true,alpha:false,powerPreference:'low-power',preserveDrawingBuffer:false});
  if(!gl)throw new Error('WebGL2 is required for this mesh viewer.');
  function shader(kind,source){const s=gl.createShader(kind);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)){const message=gl.getShaderInfoLog(s);gl.deleteShader(s);throw new Error(message);}return s;}
  const vertex=shader(gl.VERTEX_SHADER,VERTEX),fragment=shader(gl.FRAGMENT_SHADER,FRAGMENT),program=gl.createProgram();
  gl.attachShader(program,vertex);gl.attachShader(program,fragment);gl.linkProgram(program);gl.deleteShader(vertex);gl.deleteShader(fragment);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);gl.enable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);gl.clearColor(.965,.979,.988,1);
  const uniforms=Object.fromEntries(['mvp','view','center','radius','zUp','linePass','tint'].map(n=>[n,gl.getUniformLocation(program,n)]));
  const vao=gl.createVertexArray();gl.bindVertexArray(vao);
  const buffers={};
  for(const name of['position','normal','color']){const b=gl.createBuffer();buffers[name]=b;gl.bindBuffer(gl.ARRAY_BUFFER,b);const at=gl.getAttribLocation(program,name);gl.enableVertexAttribArray(at);gl.vertexAttribPointer(at,3,gl.FLOAT,false,0,0);}
  buffers.faces=gl.createBuffer();buffers.edges=gl.createBuffer();let faceCount=0,edgeCount=0,vertices=0,displayPositions=null,currentBounds=null;
  function setMesh(data){
    vertices=data.n;faceCount=data.triangles.length;displayPositions=new Float32Array(data.n*3);
    gl.bindVertexArray(vao);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,buffers.faces);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,data.triangles,gl.STATIC_DRAW);
    const edges=new Uint32Array(data.faces*6);
    for(let i=0,j=0;i<data.triangles.length;i+=3){const a=data.triangles[i],b=data.triangles[i+1],c=data.triangles[i+2];edges.set([a,b,b,c,c,a],j);j+=6;}
    edgeCount=edges.length;gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,buffers.edges);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,edges,gl.STATIC_DRAW);
    for(const name of['position','normal','color']){gl.bindBuffer(gl.ARRAY_BUFFER,buffers[name]);gl.bufferData(gl.ARRAY_BUFFER,vertices*12,gl.DYNAMIC_DRAW);}
  }
  function resize(){
    const rect=canvas.getBoundingClientRect(),ratio=Math.min(window.devicePixelRatio||1,2),area=rect.width*rect.height*ratio*ratio,scale=area>LIMITS.pixels?Math.sqrt(LIMITS.pixels/area):1;
    const width=Math.max(1,Math.floor(rect.width*ratio*scale)),height=Math.max(1,Math.floor(rect.height*ratio*scale));
    if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}gl.viewport(0,0,width,height);
  }
  function begin(bounds,camera,zUp){
    resize();gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.useProgram(program);gl.bindVertexArray(vao);currentBounds=bounds;
    const eye=[Math.sin(camera.yaw)*Math.cos(camera.pitch)*camera.distance,Math.sin(camera.pitch)*camera.distance,Math.cos(camera.yaw)*Math.cos(camera.pitch)*camera.distance];
    const view=lookAt(eye,[0,0,0],[0,1,0]),mvp=multiply4(perspective(Math.PI/4,canvas.width/canvas.height,.015,60),view);
    gl.uniformMatrix4fv(uniforms.mvp,false,mvp);gl.uniformMatrix4fv(uniforms.view,false,view);gl.uniform3fv(uniforms.center,[0,0,0]);gl.uniform1f(uniforms.radius,1);gl.uniform1i(uniforms.zUp,zUp?1:0);
  }
  function draw(positions,normals,colors,{lines=false,tint=[.08,.23,.29,.38]}={}){
    // Center/scale in JavaScript double precision before the float32 GPU upload.
    for(let i=0;i<positions.length;i++)displayPositions[i]=(positions[i]-currentBounds.center[i%3])/currentBounds.radius;
    for(const [name,array]of[['position',displayPositions],['normal',normals],['color',colors]]){gl.bindBuffer(gl.ARRAY_BUFFER,buffers[name]);gl.bufferSubData(gl.ARRAY_BUFFER,0,array);}
    gl.uniform1i(uniforms.linePass,lines?1:0);gl.uniform4fv(uniforms.tint,tint);
    if(lines){gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,buffers.edges);gl.drawElements(gl.LINES,edgeCount,gl.UNSIGNED_INT,0);gl.depthMask(true);gl.disable(gl.BLEND);}
    else{gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(1,1);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,buffers.faces);gl.drawElements(gl.TRIANGLES,faceCount,gl.UNSIGNED_INT,0);gl.disable(gl.POLYGON_OFFSET_FILL);}
  }
  return{setMesh,begin,draw,gl};
}

function start(){
  const $=id=>document.getElementById(id),ids=['scene','empty','sequence','sequence-label','mode','mode-label','split-note','play','timeline','speed','time','linear','wireframe','loop','reset','ratio','bytes','max-error','error-budget','coverage','shape','method','byte-scope','rms-error','display-error','preview-bytes','description','provenance','download-note','sample-note','heatmap','heatmap-end','render-info','status'];
  const el=Object.fromEntries(ids.map(id=>[id,$(id)]));
  let report;try{report=JSON.parse($('mesh-report').textContent);}catch(_){el.status.textContent='A built mesh study with embedded data is required.';el.status.classList.add('error');return;}
  let renderer;try{renderer=createRenderer(el.scene);}catch(error){el.empty.textContent=error.message;el.status.textContent=error.message;el.status.classList.add('error');return;}
  if(report.description)el.description.textContent=report.description;
  if(report.provenance_note)el.provenance.textContent=report.provenance_note;
  const state={data:null,row:null,bounds:null,positions:null,referencePositions:null,normals:null,referenceNormals:null,colors:null,referenceColors:null,time:0,playing:false,raf:0,lastTick:0,lastDraw:0,loadGeneration:0,camera:{yaw:.45,pitch:.24,distance:3.2}};
  const units=report.coordinate_unit||'source units',timeUnit=report.time_unit||'s';
  const format=v=>Number.isFinite(v)?v===0?'0':v.toPrecision(4):'—';
  function status(message,error=false){el.status.textContent=message;el.status.classList.toggle('error',error);}
  function pause(){state.playing=false;el.play.textContent='Play';el.play.setAttribute('aria-label','Play animation');if(state.raf){cancelAnimationFrame(state.raf);state.raf=0;}state.lastTick=0;}
  function requestDraw(){if(!state.raf&&!document.hidden)state.raf=requestAnimationFrame(tick);}
  function tick(now){
    state.raf=0;
    if(!state.data)return;
    if(state.playing&&state.lastDraw&&now-state.lastDraw<1000/LIMITS.fps){requestDraw();return;}
    if(state.playing&&state.lastTick){state.time+=Math.min(.15,(now-state.lastTick)/1000)*Number(el.speed.value);const end=state.data.times[state.data.t-1];if(state.time>end){if(el.loop.checked)state.time=state.data.times[0];else{state.time=end;pause();}}}
    state.lastTick=now;state.lastDraw=now;render();if(state.playing)requestDraw();
  }
  function render(){
    const d=state.data;if(!d)return;
    const mode=el.mode.value,view=playbackFrame(d,state.time,mode,el.linear.checked),kind=mode==='reference'?'reference':'decoded';
    const sampled=samplePositions(d,kind,view.time,state.positions,{linear:view.linear});
    computeNormals(state.positions,d.triangles,state.normals);
    const refStart=view.lower*d.n*3;
    for(let i=0;i<d.n;i++){
      let c=[.15,.57,.60];
      if(mode==='error'){const at=refStart+i*3;c=errorColor(Math.hypot(d.reference[at]-d.decoded[at],d.reference[at+1]-d.decoded[at+1],d.reference[at+2]-d.decoded[at+2]),state.row.epsilon);}
      else if(mode==='reference')c=[.41,.52,.64];
      state.colors.set(c,i*3);
    }
    renderer.begin(state.bounds,state.camera,report.up_axis==='z');renderer.draw(state.positions,state.normals,state.colors);
    if(el.wireframe.checked)renderer.draw(state.positions,state.normals,state.colors,{lines:true});
    if(mode==='overlay'){samplePositions(d,'reference',view.time,state.referencePositions);computeNormals(state.referencePositions,d.triangles,state.referenceNormals);renderer.draw(state.referencePositions,state.referenceNormals,state.referenceColors,{lines:true,tint:[.91,.43,.15,.72]});}
    const first=d.times[0],last=d.times[d.t-1],duration=last-first;
    el.timeline.value=duration?(state.time-first)/duration:0;
    el.time.textContent=`${view.time.toFixed(3)} / ${last.toFixed(3)} ${timeUnit}`;
    el['sample-note'].textContent=sampled.interpolated?'Linear interpolation of decoded frames · no intermediate-time error certificate.':`Original sample ${view.lower+1} / ${d.t} · source-frame comparison; native tolerance audited here.`;
    el['render-info'].textContent=`${d.n.toLocaleString()} vertices · ${d.faces.toLocaleString()} triangles · ${state.row.split||'study'} · all shown`;
    el['mode-label'].textContent={decoded:'Decoded surface',reference:'Original surface',overlay:'Original wireframe overlay',error:'Position error at source frames'}[mode];
    el.heatmap.classList.toggle('hidden',mode!=='error');el.linear.disabled=mode!=='decoded';
  }
  let chain=Promise.resolve();
  function choose(index){
    const generation=++state.loadGeneration;pause();state.data=null;el.play.disabled=true;el.empty.classList.remove('hidden');el.empty.textContent='Decoding one bounded comparison export…';
    chain=chain.catch(()=>{}).then(async()=>{
      if(generation!==state.loadGeneration)return;
      const row=report.sequences[index],embedded=$('mesh-data-'+row.id);if(!embedded)throw new Error('Missing embedded mesh sequence.');
      const data=await decodeMeshView(embeddedBytes(embedded.textContent.trim()));
      if(generation!==state.loadGeneration)return;
      const audited=auditPreview(data),expected=row.display_audit;
      if(expected&&(Math.abs(audited.max-expected.comparison_max_error)>1e-9||Math.abs(audited.rms-expected.comparison_rms_error)>1e-9))throw new Error('Independent display audit differs from the packaged preview.');
      state.data=data;state.row=row;state.bounds=meshBounds(data);state.time=data.times[0];state.lastDraw=0;
      const size=data.n*3;state.positions=new Float32Array(size);state.referencePositions=new Float32Array(size);state.normals=new Float32Array(size);state.referenceNormals=new Float32Array(size);state.colors=new Float32Array(size);state.referenceColors=new Float32Array(size);state.referenceColors.fill(.5);
      renderer.setMesh(data);state.camera={yaw:.45,pitch:.24,distance:3.2};
      el['sequence-label'].textContent=row.name||row.id;el['split-note'].textContent=row.notes||`${row.split||'Study'} sequence · ${data.t} original frame times`;
      const original=row.raw_bytes??row.raw_coordinate_bytes,ratio=original/row.native_bytes;
      el.ratio.textContent=`${ratio.toFixed(2)}× smaller`;el.bytes.textContent=`${formatBytes(original)} → ${formatBytes(row.native_bytes)}`;
      el['max-error'].textContent=`${format(row.max_error)} ${units}`;el['error-budget'].textContent=`Budget ${format(row.epsilon)} ${units} · original frame times`;
      el.shape.textContent=`${data.n.toLocaleString()} vertices × ${data.t} times · ${data.faces.toLocaleString()} faces`;
      el.method.textContent=row.method||'Measured policy';el['byte-scope'].textContent=row.byte_scope||'Native coordinate archive; triangle connectivity and other attributes are separate.';
      el['rms-error'].textContent=`${format(row.rms_error)} ${units}`;el['display-error'].textContent=`${format(audited.max)} ${units}`;el['preview-bytes'].textContent=formatBytes(row.preview_bytes??data.comparisonBytes);el['heatmap-end'].textContent=`${format(row.epsilon)} ${units}`;
      el['download-note'].textContent=`Embedded comparison data: ${formatBytes(report.preview_total_bytes)}. Total HTML includes this reference export, application code and base64 overhead.`;
      el.empty.classList.add('hidden');el.play.disabled=false;status(`Ready · independent float32 display audit: ${audited.samples.toLocaleString()} vertex samples, max ${format(audited.max)} ${units}. Native and display audits remain separate.`);requestDraw();
    }).catch(error=>{if(generation===state.loadGeneration){el.empty.textContent=error.message;status(error.message,true);}});
  }
  for(const[row,i]of report.sequences.map((r,i)=>[r,i])){const option=document.createElement('option');option.value=i;option.textContent=row.name||row.id;el.sequence.append(option);}
  el.sequence.addEventListener('change',()=>choose(Number(el.sequence.value)));
  el.play.addEventListener('click',()=>{if(!state.data)return;if(state.playing)pause();else{state.playing=true;state.lastTick=0;el.play.textContent='Pause';el.play.setAttribute('aria-label','Pause animation');requestDraw();}});
  el.timeline.addEventListener('input',()=>{if(!state.data)return;const d=state.data;state.time=d.times[0]+Number(el.timeline.value)*(d.times[d.t-1]-d.times[0]);state.lastTick=0;requestDraw();});
  for(const key of['mode','linear','wireframe'])el[key].addEventListener('change',requestDraw);
  el.reset.addEventListener('click',()=>{state.camera={yaw:.45,pitch:.24,distance:3.2};requestDraw();});
  let pointer=null;
  el.scene.addEventListener('pointerdown',event=>{pointer={id:event.pointerId,x:event.clientX,y:event.clientY};el.scene.setPointerCapture(event.pointerId);});
  el.scene.addEventListener('pointermove',event=>{if(!pointer||pointer.id!==event.pointerId)return;state.camera.yaw+=(event.clientX-pointer.x)*.008;state.camera.pitch=clamp(state.camera.pitch+(event.clientY-pointer.y)*.008,-1.45,1.45);pointer.x=event.clientX;pointer.y=event.clientY;requestDraw();});
  for(const name of['pointerup','pointercancel'])el.scene.addEventListener(name,()=>{pointer=null;});
  el.scene.addEventListener('wheel',event=>{event.preventDefault();state.camera.distance=clamp(state.camera.distance*Math.exp(event.deltaY*.001),1.05,12);requestDraw();},{passive:false});
  window.addEventListener('resize',requestDraw);document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();else requestDraw();});
  el.scene.addEventListener('webglcontextlost',event=>{event.preventDefault();pause();el.empty.classList.remove('hidden');el.empty.textContent='WebGL context lost. Reload this offline page to restore it.';status('WebGL context lost.',true);});
  choose(0);
}
if(typeof document!=='undefined')start();

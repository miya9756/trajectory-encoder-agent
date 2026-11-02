/* Portable decoded comparison data. This is not a native trajectory decoder. */
export const LIMITS=Object.freeze({vertices:8192,frames:4096,samples:1048576,faces:10000,header:65536,raw:32*1024*1024,compressed:16*1024*1024,totalEmbedded:32*1024*1024,pixels:2000000,fps:30});
const MAGIC='MVIEW001';
const fail=message=>{throw new Error(message);};
function integer(value,low,high,label){if(!Number.isSafeInteger(value)||value<low||value>high)fail(`Invalid ${label}.`);return value;}
function crc32(bytes){const table=new Uint32Array(256);for(let i=0;i<256;i++){let x=i;for(let k=0;k<8;k++)x=x&1?0xedb88320^(x>>>1):x>>>1;table[i]=x>>>0;}let c=0xffffffff;for(const b of bytes)c=table[(c^b)&255]^(c>>>8);return(c^0xffffffff)>>>0;}
function descriptors(shape,faces){
  if(!Array.isArray(shape)||shape.length!==3)fail('Expected frame-major [frames,vertices,3] mesh shape.');
  const t=integer(shape[0],1,LIMITS.frames,'frame count'),n=integer(shape[1],1,LIMITS.vertices,'vertex count');
  if(shape[2]!==3||t*n>LIMITS.samples)fail('Mesh sample count exceeds preview limits.');
  integer(faces,1,LIMITS.faces,'face count');
  let offset=0;const arrays={};
  for(const[name,size]of[['reference',t*n*12],['decoded',t*n*12],['times',t*8],['triangles',faces*12]]){arrays[name]={offset,bytes:size};offset+=size;}
  if(offset>LIMITS.raw)fail('Decoded comparison payload exceeds byte cap.');
  return{arrays,bytes:offset,t,n,faces};
}
async function gunzip(bytes,expected){
  if(typeof DecompressionStream==='undefined')fail('This viewer needs gzip DecompressionStream support.');
  const reader=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
  const chunks=[];let size=0;
  try{while(true){const{done,value}=await reader.read();if(done)break;size+=value.byteLength;if(size>expected){await reader.cancel();fail('Decompressed preview exceeds declared byte cap.');}chunks.push(value);}}
  catch(error){try{await reader.cancel();}catch(_){}throw error;}
  if(size!==expected)fail('Mesh payload length differs from the declared arrays.');
  const output=new Uint8Array(size);let at=0;for(const chunk of chunks){output.set(chunk,at);at+=chunk.byteLength;}return output;
}
export function embeddedBytes(text){
  if(typeof text!=='string'||text.length>Math.ceil((LIMITS.compressed+LIMITS.header+12)*4/3)+8||!/^[A-Za-z0-9+/]*={0,2}$/.test(text)||text.length%4)fail('Invalid bounded embedded mesh data.');
  const str=atob(text),a=new Uint8Array(str.length);for(let i=0;i<str.length;i++)a[i]=str.charCodeAt(i);return a.buffer;
}
export async function decodeMeshView(buffer){
  if(!(buffer instanceof ArrayBuffer)||buffer.byteLength<14||buffer.byteLength>LIMITS.header+LIMITS.compressed+12)fail('Invalid mesh preview byte length.');
  const bytes=new Uint8Array(buffer),view=new DataView(buffer);
  if(String.fromCharCode(...bytes.subarray(0,8))!==MAGIC)fail('Not an MVIEW001 comparison export.');
  const length=integer(view.getUint32(8,true),2,LIMITS.header,'header byte count');if(12+length>bytes.length)fail('Truncated mesh header.');
  let header;try{header=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes.subarray(12,12+length)));}catch(_){fail('Invalid mesh preview JSON.');}
  if(!header||header.schema!==1||header.compression!=='gzip'||header.display_dtype!=='float32'||!['float32','float64'].includes(header.source_dtype)||header.full_coverage!==true||header.fixed_connectivity!==true)fail('Unsupported mesh preview schema or fidelity contract.');
  const shuffle=header.byte_shuffle===undefined?1:header.byte_shuffle;
  if(shuffle!==1&&shuffle!==4)fail('Unsupported mesh preview byte-shuffle mode.');
  const expected=descriptors(header.shape,header.faces);
  if(header.raw_bytes!==expected.bytes||!header.arrays||Object.keys(header.arrays).length!==4)fail('Mesh payload dimensions disagree.');
  for(const name of Object.keys(expected.arrays)){const a=header.arrays[name],b=expected.arrays[name];if(!a||a.offset!==b.offset||a.bytes!==b.bytes)fail('Mesh arrays must exactly partition the payload.');}
  if(header.compressed_bytes!==bytes.length-12-length||header.compressed_bytes>LIMITS.compressed)fail('Compressed mesh length differs.');
  integer(header.payload_crc32,0,0xffffffff,'payload checksum');
  const stored=await gunzip(bytes.subarray(12+length),expected.bytes);
  let payload=stored;
  if(shuffle===4){
    if(expected.bytes%4)fail('Shuffled mesh payload must contain complete four-byte lanes.');
    payload=new Uint8Array(expected.bytes);const words=expected.bytes/4;
    for(let lane=0;lane<4;lane++)for(let i=0;i<words;i++)payload[i*4+lane]=stored[lane*words+i];
  }
  if(crc32(payload)!==header.payload_crc32)fail('Mesh numerical payload checksum differs.');
  // Array offsets can be unaligned: use aligned views only when possible and
  // copy through DataView for float64 times on odd-sized vertex tensors.
  function array(name,Type,size,getter){
    const off=expected.arrays[name].offset;
    const little=new Uint8Array(new Uint32Array([1]).buffer)[0]===1;
    if(little&&off%Type.BYTES_PER_ELEMENT===0)return new Type(payload.buffer,off,size);
    const out=new Type(size),data=new DataView(payload.buffer);
    for(let i=0;i<size;i++)out[i]=data[getter](off+i*Type.BYTES_PER_ELEMENT,true);return out;
  }
  const {t,n,faces}=expected;
  const reference=array('reference',Float32Array,t*n*3,'getFloat32'),decoded=array('decoded',Float32Array,t*n*3,'getFloat32');
  const times=array('times',Float64Array,t,'getFloat64'),triangles=array('triangles',Uint32Array,faces*3,'getUint32');
  for(let i=0;i<reference.length;i++)if(!Number.isFinite(reference[i])||!Number.isFinite(decoded[i]))fail('Mesh positions must be finite for every original vertex.');
  for(let i=0;i<t;i++)if(!Number.isFinite(times[i])||i&&(!(times[i]>times[i-1])||!Number.isFinite(times[i]-times[i-1])))fail('Mesh times must be finite and strictly increasing.');
  for(let i=0;i<triangles.length;i+=3){const a=triangles[i],b=triangles[i+1],c=triangles[i+2];if(a>=n||b>=n||c>=n||a===b||b===c||a===c)fail('Triangle must index three distinct original vertices.');}
  return{reference,decoded,times,triangles,t,n,faces,shape:header.shape,header,comparisonBytes:buffer.byteLength,rawBufferBytes:payload.byteLength};
}
export function frameAtTime(times,time){
  if(!times.length||!Number.isFinite(time))return 0;
  let a=0,b=times.length;while(a<b){const m=(a+b)>>>1;if(times[m]<=time)a=m+1;else b=m;}return Math.max(0,Math.min(times.length-1,a-1));
}
export function samplePositions(data,kind,time,out,{linear=false}={}){
  if(!data||!(out instanceof Float32Array)||out.length!==data.n*3||!['reference','decoded'].includes(kind)||!Number.isFinite(time))fail('Invalid mesh sample request.');
  const lower=frameAtTime(data.times,time),upper=Math.min(data.t-1,lower+1),span=data.times[upper]-data.times[lower];
  const fraction=linear&&span>0?Math.max(0,Math.min(1,(time-data.times[lower])/span)):0;
  const source=data[kind],start=lower*data.n*3,next=upper*data.n*3;
  if(fraction===0)out.set(source.subarray(start,start+out.length));
  else for(let i=0;i<out.length;i++)out[i]=Math.fround(source[start+i]*(1-fraction)+source[next+i]*fraction);
  return{lower,upper,fraction,interpolated:fraction>0,time:fraction>0?time:data.times[lower]};
}
export function computeNormals(positions,triangles,out){
  if(!(positions instanceof Float32Array)||!(triangles instanceof Uint32Array)||!(out instanceof Float32Array)||out.length!==positions.length||positions.length%3||triangles.length%3)fail('Malformed mesh normal buffers.');
  out.fill(0);
  for(let i=0;i<triangles.length;i+=3){const a=triangles[i]*3,b=triangles[i+1]*3,c=triangles[i+2]*3;if(a+2>=positions.length||b+2>=positions.length||c+2>=positions.length)fail('Normal triangle index out of bounds.');
    const ux=positions[b]-positions[a],uy=positions[b+1]-positions[a+1],uz=positions[b+2]-positions[a+2],vx=positions[c]-positions[a],vy=positions[c+1]-positions[a+1],vz=positions[c+2]-positions[a+2];
    let nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx;
    const scale=Math.max(Math.abs(nx),Math.abs(ny),Math.abs(nz));
    if(scale>0){nx/=scale;ny/=scale;nz/=scale;const length=Math.hypot(nx,ny,nz);nx/=length;ny/=length;nz/=length;}
    for(const j of[a,b,c]){out[j]+=nx;out[j+1]+=ny;out[j+2]+=nz;}
  }
  for(let i=0;i<out.length;i+=3){const length=Math.hypot(out[i],out[i+1],out[i+2]);if(length>0){out[i]/=length;out[i+1]/=length;out[i+2]/=length;}else{out[i]=0;out[i+1]=1;out[i+2]=0;}}
  return out;
}
export function auditPreview(data){
  let max=0,sum=0;
  for(let i=0;i<data.reference.length;i+=3){const error=Math.hypot(data.reference[i]-data.decoded[i],data.reference[i+1]-data.decoded[i+1],data.reference[i+2]-data.decoded[i+2]);max=Math.max(max,error);sum+=error*error;}
  return{max,rms:Math.sqrt(sum/(data.t*data.n)),vertices:data.n,frames:data.t,samples:data.t*data.n};
}
export function meshBounds(data){
  const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
  for(const source of[data.reference,data.decoded])for(let i=0;i<source.length;i+=3)for(let k=0;k<3;k++){low[k]=Math.min(low[k],source[i+k]);high[k]=Math.max(high[k],source[i+k]);}
  const center=low.map((a,k)=>a/2+high[k]/2),radius=Math.max(...high.map((a,k)=>a-low[k]))*.66;
  return{center,radius:Math.max(radius,1e-7)};
}
export function errorColor(error,epsilon){const f=epsilon>0?Math.max(0,Math.min(1,error/epsilon)):0;const a=f<.5?[.10,.60,.61]:[.99,.76,.27],b=f<.5?[.99,.76,.27]:[.86,.24,.27],u=f<.5?f*2:(f-.5)*2;return a.map((v,i)=>v+(b[i]-v)*u);}

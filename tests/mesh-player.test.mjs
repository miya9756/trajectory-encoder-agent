import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {gzipSync} from 'node:zlib';

const source=await readFile(new URL('../trajectory_agent/web/mesh/codec.js',import.meta.url),'utf8');
const codecUrl='data:text/javascript;base64,'+Buffer.from(source).toString('base64');
const api=await import(codecUrl);
const appSource=await readFile(new URL('../trajectory_agent/web/mesh/mesh.js',import.meta.url),'utf8');
const app=await import('data:text/javascript;base64,'+Buffer.from(appSource.replace("from './codec.js'",'from '+JSON.stringify(codecUrl))).toString('base64'));

function crc32(bytes){let c=0xffffffff;for(const b of bytes){c^=b;for(let j=0;j<8;j++)c=(c&1)?0xedb88320^(c>>>1):c>>>1;}return(c^0xffffffff)>>>0;}
function fixture({header:change={},payloadExtra=0,modify=null,checksum=null,shuffle=1}={}){
  const ref=new Float32Array([0,0,0, 1,0,0, 1,0,1, 0,0,1, 0,.1,0, 1,.2,0, 1,.3,1, 0,.2,1]);
  const dec=ref.slice();dec[0]=.003;dec[1]=.004;
  const times=new Float64Array([.1,.8]),tri=new Uint32Array([0,1,2,0,2,3]);
  if(modify)modify({ref,dec,times,tri});
  const chunks=[ref,dec,times,tri].map(a=>Buffer.from(a.buffer));
  const payload=Buffer.concat([...chunks,Buffer.alloc(payloadExtra)]);
  let stored=payload;
  if(shuffle===4){stored=Buffer.alloc(payload.length);const words=payload.length/4;for(let lane=0;lane<4;lane++)for(let i=0;i<words;i++)stored[lane*words+i]=payload[i*4+lane];}
  const compressed=gzipSync(stored);
  const header={schema:1,shape:[2,4,3],faces:2,compression:'gzip',raw_bytes:232,compressed_bytes:compressed.length,
    arrays:{reference:{offset:0,bytes:96},decoded:{offset:96,bytes:96},times:{offset:192,bytes:16},triangles:{offset:208,bytes:24}},
    byte_shuffle:shuffle,payload_crc32:checksum??crc32(payload),source_dtype:'float32',display_dtype:'float32',full_coverage:true,fixed_connectivity:true,...change};
  const json=Buffer.from(JSON.stringify(header)),length=Buffer.alloc(4);length.writeUInt32LE(json.length);
  const blob=Buffer.concat([Buffer.from('MVIEW001'),length,json,compressed]);
  return blob.buffer.slice(blob.byteOffset,blob.byteOffset+blob.byteLength);
}

test('portable mesh keeps original vertex rows, triangle indices and nonuniform times',async()=>{
  const d=await api.decodeMeshView(fixture());assert.deepEqual(d.shape,[2,4,3]);assert.deepEqual([...d.times],[.1,.8]);assert.deepEqual([...d.triangles],[0,1,2,0,2,3]);
  assert.equal(d.rawBufferBytes,232);assert.equal(d.n,4);assert.equal(d.t,2);assert.equal(d.faces,2);assert.equal(d.reference.buffer,d.decoded.buffer);
  const q=api.auditPreview(d);assert.equal(q.samples,8);assert.ok(Math.abs(q.max-.005)<1e-8);assert.ok(Math.abs(q.rms-.005/Math.sqrt(8))<1e-8);
});
test('four-byte lane shuffle restores every source bit including float64 times',async()=>{
  const plain=await api.decodeMeshView(fixture()),shuffled=await api.decodeMeshView(fixture({shuffle:4}));
  for(const key of['reference','decoded','times','triangles'])assert.deepEqual(new Uint8Array(shuffled[key].buffer,shuffled[key].byteOffset,shuffled[key].byteLength),new Uint8Array(plain[key].buffer,plain[key].byteOffset,plain[key].byteLength));
  assert.equal(shuffled.header.byte_shuffle,4);assert.deepEqual(api.auditPreview(shuffled),api.auditPreview(plain));
  const legacy=await api.decodeMeshView(fixture({header:{byte_shuffle:undefined}}));assert.deepEqual([...legacy.times],[...plain.times]);
});
test('unknown byte shuffle modes and incorrectly shuffled checksum are rejected',async()=>{
  for(const mode of[0,2,8,true,null,'4'])await assert.rejects(api.decodeMeshView(fixture({header:{byte_shuffle:mode}})),/shuffle/);
  await assert.rejects(api.decodeMeshView(fixture({shuffle:4,checksum:123})),/checksum/);
  await assert.rejects(api.decodeMeshView(fixture({header:{byte_shuffle:4}})),/checksum/);
});
test('declared frame, vertex, face and sample caps reject before decoded allocation',async()=>{
  for(const header of[{shape:[2,8193,3]},{shape:[4097,4,3]},{shape:[4096,8192,3]},{faces:10001},{raw_bytes:33*1024*1024}])await assert.rejects(api.decodeMeshView(fixture({header})),/limit|count|payload|dimensions/i);
});
test('full coverage and fixed connectivity are mandatory mesh preview contracts',async()=>{
  for(const header of[{full_coverage:false},{fixed_connectivity:false},{display_dtype:'float64'},{source_dtype:'int32'}])await assert.rejects(api.decodeMeshView(fixture({header})),/schema|contract/i);
});
test('array descriptors must be exact and native checksum is validated',async()=>{
  await assert.rejects(api.decodeMeshView(fixture({checksum:123})),/checksum/);
  await assert.rejects(api.decodeMeshView(fixture({header:{arrays:{}}})),/dimension|partition/);
  await assert.rejects(api.decodeMeshView(fixture({payloadExtra:16})),/exceeds declared/);
});
test('out-of-range and repeated triangle indices are rejected',async()=>{
  await assert.rejects(api.decodeMeshView(fixture({modify:({tri})=>{tri[0]=4;}})),/Triangle/);
  await assert.rejects(api.decodeMeshView(fixture({modify:({tri})=>{tri[0]=tri[1];}})),/Triangle/);
});
test('all original positions and source times must be finite and ordered',async()=>{
  await assert.rejects(api.decodeMeshView(fixture({modify:({ref})=>{ref[0]=NaN;}})),/finite/);
  await assert.rejects(api.decodeMeshView(fixture({modify:({times})=>{times[1]=times[0];}})),/times/);
});
test('linear decoded sampling uses actual times and preserves source-frame comparisons',async()=>{
  const d=await api.decodeMeshView(fixture()),out=new Float32Array(12);
  const sampled=api.samplePositions(d,'decoded',.45,out,{linear:true});assert.equal(sampled.lower,0);assert.equal(sampled.upper,1);assert.ok(Math.abs(sampled.fraction-.5)<1e-14);
  assert.ok(Math.abs(out[1]-(d.decoded[1]+d.decoded[13])/2)<1e-8);
  const snap=api.samplePositions(d,'reference',.45,out);assert.equal(snap.time,.1);assert.equal(snap.interpolated,false);assert.deepEqual([...out],[...d.reference.slice(0,12)]);
  assert.equal(api.frameAtTime(d.times,-1),0);assert.equal(api.frameAtTime(d.times,2),1);
  assert.equal(app.playbackFrame(d,.45,'decoded',true).time,.45);
  assert.equal(app.playbackFrame(d,.45,'error',true).time,.1);
  assert.equal(app.playbackFrame(d,.45,'overlay',true).linear,false);
  assert.equal(app.playbackFrame(d,.45,'reference',true).linear,false);
});
test('normals are finite for flat, degenerate and extreme meshes',()=>{
  const tri=new Uint32Array([0,1,2]),out=new Float32Array(9);
  api.computeNormals(new Float32Array([0,0,0,1,0,0,0,0,1]),tri,out);assert.deepEqual([...out],[0,-1,0,0,-1,0,0,-1,0]);
  api.computeNormals(new Float32Array(9),tri,out);assert.ok([...out].every(Number.isFinite));
  api.computeNormals(new Float32Array([0,0,0,3e38,0,0,0,0,3e38]),tri,out);assert.ok([...out].every(Number.isFinite));
});
test('camera projection is finite and targets the mesh center',()=>{
  const view=app.lookAt([0,0,3],[0,0,0],[0,1,0]),m=app.multiply4(app.perspective(Math.PI/4,1,.01,60),view);
  assert.ok([...m].every(Number.isFinite));assert.equal(m[12],0);assert.equal(m[13],0);assert.equal(m[15],3);
});
test('embedded parsing rejects invalid base64 and the application has no remote runtime dependencies',()=>{
  const data=new Uint8Array([0,1,2,255]);assert.deepEqual([...new Uint8Array(api.embeddedBytes(Buffer.from(data).toString('base64')))],[...data]);assert.throws(()=>api.embeddedBytes('???'));
  assert.ok(!/https?:\/\//.test(appSource));assert.ok(appSource.includes("state.playing)requestDraw()"));assert.ok(appSource.includes("mode==='decoded'&&linear"));
});

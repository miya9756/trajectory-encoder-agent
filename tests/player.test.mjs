import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

const source = await readFile(new URL('../trajectory_agent/web/player/player.js', import.meta.url),'utf8');
const {parsePreview,frameAtTime,trackColor,previewBounds,projectedPoint,formatBytes,embeddedPreviewBuffer,embedOptions,LIMITS} = await import(`data:text/javascript;base64,${Buffer.from(source).toString('base64')}`);

function fixture({n=2,t=3,d=3,header={},positions=null,valid=null,sourceValid=null,retained=null,times=null}={}) {
  const meta = {v:1,source_dtype:'float64',source_shape:[n,t,d],shape:[n,t,d],packet_row_start:100,packet_row_stop:100+n,original_ids:Array.from({length:n},(_,i)=>100+i),...header};
  const json = Buffer.from(JSON.stringify(meta));
  const bytes = new ArrayBuffer(12+json.length+8*t+4*n*t*d+2*n*t+n);
  const out = new Uint8Array(bytes), view = new DataView(bytes);
  out.set(Buffer.from('TVIEW001')); view.setUint32(8,json.length,true); out.set(json,12); let at=12+json.length;
  for (let j=0;j<t;j++,at+=8) view.setFloat64(at,times?.[j]??[1,1.05,4][j]??j+4,true);
  for (let k=0;k<n*t*d;k++,at+=4) view.setFloat32(at,positions?.[k]??k/10,true);
  out.set(valid??new Uint8Array(n*t).fill(1),at); at+=n*t;
  out.set(sourceValid??new Uint8Array(n*t).fill(1),at); at+=n*t;
  out.set(retained??new Uint8Array(n).fill(1),at);
  return bytes;
}

test('binary preview retains global IDs, nonuniform source times and little-endian coordinates',()=>{
  const p=parsePreview(fixture());
  assert.deepEqual(p.ids,[100,101]); assert.deepEqual([...p.times],[1,1.05,4]);
  assert.equal(p.positions[1],Math.fround(.1)); assert.equal(p.dimensions,3);
});
test('2D preview and dropped tracks preserve original slots and source visibility',()=>{
  const positions=[0,1,2,3,4,5,NaN,NaN,NaN,NaN,NaN,NaN];
  const p=parsePreview(fixture({d:2,positions,valid:[1,1,1,0,0,0],retained:[1,0]}));
  assert.deepEqual([...p.valid],[1,1,1,0,0,0]);assert.equal(p.sourceValid[3],1);assert.equal(p.retained[1],0);assert.ok(Number.isNaN(p.positions[6]));
});
test('identity and coverage inconsistencies are rejected',()=>{
  assert.throws(()=>parsePreview(fixture({header:{original_ids:[100,100]}})),/identities/);
  assert.throws(()=>parsePreview(fixture({header:{original_ids:[0,1]}})),/identities/);
  assert.throws(()=>parsePreview(fixture({retained:[1,0]})),/visibility/);
  assert.throws(()=>parsePreview(fixture({sourceValid:[0,1,1,1,1,1]})),/visibility/);
  assert.throws(()=>parsePreview(fixture({valid:[2,1,1,1,1,1]})),/visibility/);
});
test('truncation, unsupported versions, oversized declarations and nonfinite visible samples are rejected',()=>{
  assert.throws(()=>parsePreview(fixture().slice(0,-1)),/length/);
  assert.throws(()=>parsePreview(fixture({header:{v:3}})),/version/);
  assert.throws(()=>parsePreview(fixture({header:{shape:[1025,3,3]}})),/track count/);
  assert.throws(()=>parsePreview(fixture({positions:[Infinity]})),/finite/);
  assert.throws(()=>parsePreview(new ArrayBuffer(LIMITS.bytes+1)),/limit/);
});
function extended(labels, edges, header={}) {
  const base=new Uint8Array(fixture({header:{v:2,labels:labels!==null,edges:edges.length/2,...header}}));
  const out=new Uint8Array(base.length+(labels?labels.length*4:0)+edges.length*4), view=new DataView(out.buffer);
  out.set(base); let at=base.length;
  for (const v of labels??[]) { view.setInt32(at,v,true); at+=4; }
  for (const v of edges) { view.setUint32(at,v,true); at+=4; }
  return out.buffer;
}
test('version 2 carries labels of the tracks and mesh edges among them',()=>{
  const p=parsePreview(extended([7,-3],[0,1]));
  assert.deepEqual([...p.labels],[7,-3]); assert.deepEqual([...p.edges],[0,1]); assert.equal(p.n,2);
  const plain=parsePreview(extended(null,[]));
  assert.equal(plain.labels,null); assert.equal(plain.edges.length,0);
  assert.equal(parsePreview(fixture()).edges.length,0);
  assert.throws(()=>parsePreview(extended(null,[0,2])),/edge/);
  assert.throws(()=>parsePreview(extended(null,[1,1])),/edge/);
  assert.throws(()=>parsePreview(extended([1,2],[0,1]).slice(0,-4)),/length/);
  assert.throws(()=>parsePreview(extended(null,[0,1],{edges:LIMITS.edges+1})),/edge count/);
  // A version 1 preview has neither, whatever its header says.
  assert.throws(()=>parsePreview(new Uint8Array([...new Uint8Array(fixture({header:{labels:true}})),0,0,0,0,0,0,0,0]).buffer),/length/);
});

test('timestamps are original ordered samples, not a uniform synthetic time axis',()=>{
  const p=parsePreview(fixture());
  assert.equal(frameAtTime(p.times,0),0);assert.equal(frameAtTime(p.times,1.04),0);
  assert.equal(frameAtTime(p.times,1.05),1);assert.equal(frameAtTime(p.times,3.9),1);assert.equal(frameAtTime(p.times,100),2);
  assert.throws(()=>parsePreview(fixture({times:[1,1,4]})),/strictly increasing/);
  assert.throws(()=>parsePreview(fixture({times:[1,NaN,4]})),/finite/);
});
test('camera bounds exclude invisible garbage and support stationary or fully absent fields',()=>{
  const p=parsePreview(fixture({n:1,t:3,d:2,positions:[2,3,1e20,1e20,2,3],valid:[1,0,1],sourceValid:[1,0,1]}));
  const b=previewBounds(p);assert.deepEqual(b.center,[2,3,0]);assert.ok(b.radius>0&&b.radius<1);
  p.valid.fill(0);assert.deepEqual(previewBounds(p),{center:[0,0,0],radius:1,empty:true});
});
test('camera projection, identity colors and byte labels are deterministic',()=>{
  const c={center:[1,2,3],radius:2,yaw:0,pitch:0,pan:[5,-3],zoom:1};
  assert.deepEqual(projectedPoint([1,2,3],c,800,600),[405,297,0]);
  assert.equal(trackColor(999),trackColor(999));assert.notEqual(trackColor(999),trackColor(998));
  assert.match(formatBytes(1024),/1 KiB/);assert.equal(formatBytes(NaN),'—');
});
test('standalone embedded previews round-trip and reject corrupt or oversized input',()=>{
  const bytes=fixture();
  const p=parsePreview(embeddedPreviewBuffer(Buffer.from(bytes).toString('base64')));
  assert.deepEqual(p.ids,[100,101]);
  assert.throws(()=>embeddedPreviewBuffer('<script>'),/encoding/);
  assert.throws(()=>embeddedPreviewBuffer('A'.repeat(Math.ceil(LIMITS.bytes*4/3)+1025)),/limit/);
});
test('an embedded view is asked for by name and its pass length is bounded',()=>{
  assert.equal(embedOptions(''),null); assert.equal(embedOptions('?preview=a.tview'),null); assert.equal(embedOptions('?embed=0'),null);
  assert.deepEqual(embedOptions('?embed=1'),{seconds:12});
  assert.deepEqual(embedOptions('?preview=previews/a.tview&embed=1&seconds=8'),{seconds:8});
  for (const s of ['','0','0.5','121','x','-3','Infinity']) assert.deepEqual(embedOptions(`?embed=1&seconds=${s}`),{seconds:12},s);
});

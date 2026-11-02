/** Real native-derived compressed fixture regression; no Python dependency. */
import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
const source=fs.readFileSync(new URL('../trajectory_agent/web/growfields/codec.js',import.meta.url),'utf8');
const {decodeBrowser}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
const asBuffer=bytes=>bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength);
for(const name of ['delta2','grouped-spatial','sparse']){
  test(`native-derived ${name}: exact decoded positions, IDs, source times and visibility`,async()=>{
    const bytes=fs.readFileSync(new URL(`fixtures/browser-codec/${name}.btrj`,import.meta.url));
    const expected=JSON.parse(fs.readFileSync(new URL(`fixtures/browser-codec/${name}.json`,import.meta.url),'utf8'));
    const actual=await decodeBrowser(asBuffer(bytes));
    assert.deepEqual(actual.shape,expected.shape);assert.deepEqual(Array.from(actual.times),expected.times);
    assert.deepEqual(Array.from(actual.valid),expected.valid);assert.deepEqual(actual.metadata.original_ids,expected.ids);assert.deepEqual(Array.from(actual.organIds),expected.organs);
    assert.equal(actual.positions.length,expected.positions.length);
    for(let i=0;i<actual.positions.length;i++)if(expected.positions[i]===null)assert.ok(Number.isNaN(actual.positions[i]));else assert.equal(actual.positions[i],expected.positions[i],`position ${i}`);
    assert.equal(actual.compressedBytes,bytes.length);
  });
}
test('truncated and malformed browser bundles fail before large allocation',async()=>{
  const bytes=fs.readFileSync(new URL('fixtures/browser-codec/sparse.btrj',import.meta.url));
  await assert.rejects(decodeBrowser(asBuffer(bytes.subarray(0,8))));
  const bad=Buffer.from(bytes);bad[0]=0;await assert.rejects(decodeBrowser(asBuffer(bad)));
  await assert.rejects(decodeBrowser(asBuffer(bytes),{maxBytes:32}));
});
test('gzip corruption cannot silently alter reconstructed data',async()=>{
  const bytes=Buffer.from(fs.readFileSync(new URL('fixtures/browser-codec/sparse.btrj',import.meta.url)));bytes[bytes.length-1]^=1;
  await assert.rejects(decodeBrowser(asBuffer(bytes)));
});
for(const name of ['delta2','grouped-spatial','sparse']){
  test(`${name}: continuous playback keeps source masks and matches independent stored-control reference`,async()=>{
    const bytes=fs.readFileSync(new URL(`fixtures/browser-codec/${name}.btrj`,import.meta.url));
    const expected=JSON.parse(fs.readFileSync(new URL(`fixtures/browser-codec/${name}.json`,import.meta.url),'utf8'));
    const data=await decodeBrowser(asBuffer(bytes)),p=new Float32Array(data.shape[0]*data.shape[2]),v=new Uint8Array(data.shape[0]);let previous=null;
    assert.equal(data.interpolation.kind,expected.interpolation_kind);
    for(const sample of expected.playback_samples){
      const actual=data.sampleAt(sample.time,p,v);assert.equal(actual.positions,p);assert.equal(actual.valid,v);if(previous)assert.equal(actual,previous);previous=actual;
      assert.deepEqual(Array.from(v),sample.valid);
      for(let i=0;i<p.length;i++)if(sample.positions[i]===null)assert.ok(Number.isNaN(p[i]));else assert.ok(Math.abs(p[i]-sample.positions[i])<=2e-6+Math.abs(sample.positions[i])*2e-7,`position ${i}`);
    }
    assert.throws(()=>data.sampleAt(NaN,p,v));assert.throws(()=>data.sampleAt(data.times[0],new Float32Array(1),v));
  });
}

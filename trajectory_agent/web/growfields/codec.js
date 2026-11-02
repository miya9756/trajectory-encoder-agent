/* Native quantized deltas / polynomial controls, re-framed with browser gzip.
   No dense reconstructed XYZ payload is required by sparse modes. */
export const BROWSER_CODEC_LIMITS = Object.freeze({header:2*1024*1024,raw:32*1024*1024,decoded:64*1024*1024,packets:2048,frames:4096,interpolation:64*1024*1024});
const BC_MAGIC='BTRJ001\n';
function bcFail(message){throw new Error(message);}
function bcInt(value,low,high,label){if(!Number.isSafeInteger(value)||value<low||value>high)bcFail(`Invalid ${label}.`);return value;}
function bcFinite(value,label){if(typeof value!=='number'||!Number.isFinite(value))bcFail(`Invalid ${label}.`);return value;}
function bcCRC32(bytes){
  const table=new Uint32Array(256);
  for(let i=0;i<256;i++){let c=i;for(let k=0;k<8;k++)c=(c&1)?0xedb88320^(c>>>1):c>>>1;table[i]=c>>>0;}
  let c=0xffffffff;for(let i=0;i<bytes.length;i++)c=table[(c^bytes[i])&255]^(c>>>8);return(c^0xffffffff)>>>0;
}
async function bcGunzip(bytes,expected){
  if(typeof DecompressionStream==='undefined')bcFail('This browser needs gzip DecompressionStream support.');
  const reader=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')).getReader();
  const chunks=[];let size=0;
  try{
    while(true){const {done,value}=await reader.read();if(done)break;size+=value.byteLength;if(size>expected){await reader.cancel();bcFail('Decompressed payload exceeds declared byte cap.');}chunks.push(value);}
  }catch(error){try{await reader.cancel();}catch(_){}throw error;}
  if(size!==expected)bcFail('Decompressed payload length differs from the header.');
  const result=new Uint8Array(size);let at=0;for(const chunk of chunks){result.set(chunk,at);at+=chunk.byteLength;}return result;
}
function bcShape(value,label){
  if(!Array.isArray(value)||value.length!==3)bcFail(`Invalid ${label}.`);
  return[bcInt(value[0],1,0x7fffffff,`${label} tracks`),bcInt(value[1],1,BROWSER_CODEC_LIMITS.frames,`${label} frames`),bcInt(value[2],2,3,`${label} dimensions`)];
}
function bcArrays(header,payload){
  if(!Array.isArray(header.arrays)||header.arrays.length>header.packets.length*8+4)bcFail('Invalid array descriptor count.');
  const result=new Map(),dv=new DataView(payload.buffer,payload.byteOffset,payload.byteLength);let offset=0;
  const types={ '|u1':[1,(p)=>dv.getUint8(p)], '|i1':[1,(p)=>dv.getInt8(p)], '|b1':[1,(p)=>dv.getUint8(p)], '<i2':[2,(p)=>dv.getInt16(p,true)],'<u2':[2,(p)=>dv.getUint16(p,true)],'<i4':[4,(p)=>dv.getInt32(p,true)],'<u4':[4,(p)=>dv.getUint32(p,true)],'<f4':[4,(p)=>dv.getFloat32(p,true)],'<f8':[8,(p)=>dv.getFloat64(p,true)],'<i8':[8,(p)=>{const b=dv.getBigInt64(p,true),n=Number(b);if(!Number.isSafeInteger(n))bcFail('Encoded integer exceeds JavaScript exact precision.');return n;}],'<u8':[8,(p)=>{const b=dv.getBigUint64(p,true),n=Number(b);if(!Number.isSafeInteger(n))bcFail('Encoded integer exceeds JavaScript exact precision.');return n;}] };
  for(const d of header.arrays){
    if(!d||typeof d.name!=='string'||d.name.length>128||result.has(d.name)||!types[d.dtype]||!Array.isArray(d.shape)||d.shape.length>4)bcFail('Invalid numerical array descriptor.');
    let count=1;for(const n of d.shape){bcInt(n,0,BROWSER_CODEC_LIMITS.raw,'array dimension');count*=n;if(!Number.isSafeInteger(count)||count>BROWSER_CODEC_LIMITS.raw)bcFail('Array count exceeds the byte cap.');}
    const [itemsize,read]=types[d.dtype],size=count*itemsize;
    if(d.offset!==offset||d.bytes!==size||offset+size>payload.byteLength)bcFail('Array descriptors do not partition the payload.');
    const start=offset;
    result.set(d.name,{shape:d.shape,dtype:d.dtype,count,get(i){bcInt(i,0,count-1,'array index');const value=read(start+i*itemsize);if(!Number.isFinite(value))bcFail('Encoded numerical record is nonfinite.');return value;}});
    offset+=size;
  }
  if(offset!==payload.byteLength)bcFail('Payload contains undescribed bytes.');return result;
}
function bcArray(arrays,name,shape,kind){
  const a=arrays.get(name);if(!a||a.shape.length!==shape.length||a.shape.some((n,i)=>n!==shape[i])||(kind&&!kind.includes(a.dtype)))bcFail(`Malformed ${name} array.`);return a;
}
function bcSafeSum(a,b){const n=a+b;if(!Number.isSafeInteger(n))bcFail('Integer reconstruction exceeds JavaScript exact precision.');return n;}
function bcValue(control,degree,u,d,q,origin){
  let value;
  if(degree===0)value=control[d]*q;
  else if(degree===1)value=((1-u)*control[d]+u*control[3+d])*q;
  else if(degree===2){const v=1-u;value=(v*v*control[d]+2*v*u*control[3+d]+u*u*control[6+d])*q;}
  else{const v=1-u;value=(v*v*v*control[d]+3*v*v*u*control[3+d]+3*v*u*u*control[6+d]+u*u*u*control[9+d])*q;}
  value+=origin[d];if(!Number.isFinite(value))bcFail('Nonfinite reconstructed position.');return value;
}
function bcDecodePacket(packet,arrays,times,positions,valid,globalShape){
  const [m,t,d]=bcShape(packet.shape,'packet shape'),[M,T,D]=globalShape;
  if(t!==T||d!==D||!['float32','float64'].includes(packet.source_dtype))bcFail('Packet and field dimensions disagree.');
  const row=bcInt(packet.row_start,0,M-m,'packet row start');
  const names=packet.arrays;if(!names||typeof names!=='object'||Array.isArray(names))bcFail('Missing packet arrays.');
  const mask=bcArray(arrays,names.valid,[Math.ceil(m*t/8)],['|u1']);let visibleCount=0;
  const seen=(i,k)=>((mask.get((i*t+k)>>>3)>>>((i*t+k)&7))&1)!==0;
  for(let i=0;i<m;i++)for(let k=0;k<t;k++)if(seen(i,k)){valid[(row+i)*t+k]=1;visibleCount++;}
  const q=packet.mode==='raw'?0:bcFinite(packet.q,'quantization step');if(packet.mode!=='raw'&&q<=0)bcFail('Quantization step must be positive.');
  if(packet.mode==='raw'||packet.mode==='quantized'||packet.mode==='delta'){
    const a=bcArray(arrays,names.values,[visibleCount,d]);
    if(packet.mode==='raw'&&!['<f4','<f8'].includes(a.dtype))bcFail('Raw coordinates must be floating point.');
    if(packet.mode!=='raw'&&!['<i4','<i8'].includes(a.dtype))bcFail('Quantized coordinates must be integers.');
    if(packet.mode==='delta'&&packet.order!==1&&packet.order!==2)bcFail('Unsupported delta order.');
    let at=0;
    for(let i=0;i<m;i++){
      const first=[0,0,0],second=[0,0,0];
      for(let k=0;k<t;k++)if(seen(i,k))for(let axis=0;axis<d;axis++){
        let value=a.get(at++);
        if(packet.mode==='delta'){first[axis]=bcSafeSum(first[axis],value);if(packet.order===2){second[axis]=bcSafeSum(second[axis],first[axis]);value=second[axis];}else value=first[axis];}
        if(packet.mode!=='raw')value*=q;
        const cast=Math.fround(value);if(!Number.isFinite(cast))bcFail('Coordinate exceeds finite float32 display range.');positions[((row+i)*t+k)*d+axis]=cast;
      }
    }
    return;
  }
  if(packet.mode!=='polynomial-runs')bcFail('Unsupported browser packet codec.');
  if(!Array.isArray(packet.origin)||packet.origin.length!==d)bcFail('Invalid polynomial origin.');
  const origin=packet.origin.map(x=>bcFinite(x,'coordinate origin'));
  const ends=arrays.get(names.ends),degrees=arrays.get(names.degrees),controls=arrays.get(names.controls),rs=arrays.get(names.run_segments),rc=arrays.get(names.run_controls);
  if(!ends||ends.dtype!=='<i4'||ends.shape.length!==1||!degrees||degrees.dtype!=='|u1'||degrees.count!==ends.count||degrees.shape.length!==1||!controls||!['<i4','<i8'].includes(controls.dtype)||controls.shape.length!==2||controls.shape[1]!==d||!rs||!rc||rs.dtype!=='<i8'||rc.dtype!=='<i8'||rs.shape.length!==1||rc.shape.length!==1||rs.count!==rc.count||rs.count<1)bcFail('Malformed temporal records.');
  const order=names.track_order?bcArray(arrays,names.track_order,[m],['<i4','<i8']):null;
  const ordered=new Uint8Array(m);let run=0,expectedSegment=0,expectedControl=0;
  const indexBytes=m*8+(rs.count-1)*4+ends.count*4;
  if(indexBytes>BROWSER_CODEC_LIMITS.interpolation)bcFail('Stored-spline interpolation index exceeds byte cap.');
  const runStarts=new Int32Array(rs.count-1),rowRunStart=new Int32Array(m),rowRunStop=new Int32Array(m),segmentSeeds=new Int32Array(ends.count);
  if(rs.get(0)!==0||rc.get(0)!==0)bcFail('Temporal run offsets must start at zero.');
  for(let orderedRow=0;orderedRow<m;orderedRow++){
    const i=order?bcInt(order.get(orderedRow),0,m-1,'track permutation'):orderedRow;
    if(ordered[i])bcFail('Track permutation contains a duplicate.');ordered[i]=1;rowRunStart[i]=run;
    for(let k=0;k<t;){
      if(!seen(i,k)){k++;continue;}
      const start=k;while(k<t&&seen(i,k))k++;const stop=k;
      if(run>=runStarts.length)bcFail('Unexpected source visibility run.');runStarts[run]=start;
      if(run+1>=rs.count||rs.get(run)!==expectedSegment||rc.get(run)!==expectedControl)bcFail('Temporal runs do not match source visibility.');
      const endSegment=bcInt(rs.get(run+1),expectedSegment,ends.count,'run segment end'),endControl=bcInt(rc.get(run+1),expectedControl+1,controls.shape[0],'run control end');
      const qc=new Float64Array(12);let controlAt=expectedControl;for(let axis=0;axis<d;axis++)qc[axis]=controls.get(controlAt*d+axis);controlAt++;
      for(let axis=0;axis<d;axis++)positions[((row+i)*t+start)*d+axis]=Math.fround(qc[axis]*q+origin[axis]);
      let a=start;
      for(let segment=expectedSegment;segment<endSegment;segment++){
        segmentSeeds[segment]=controlAt-1;
        const b=bcInt(ends.get(segment),a+1,stop-1,'segment end'),degree=bcInt(degrees.get(segment),0,3,'polynomial degree');
        for(let h=1;h<=degree;h++){if(controlAt>=endControl)bcFail('Missing polynomial controls.');for(let axis=0;axis<d;axis++)qc[h*3+axis]=controls.get(controlAt*d+axis);controlAt++;}
        const duration=times[b]-times[a];if(!(duration>0)||(!Number.isFinite(duration)&&degree))bcFail('Invalid polynomial time span.');
        for(let frame=a;frame<=b;frame++){
          const u=(times[frame]-times[a])/duration;
          for(let axis=0;axis<d;axis++){const value=Math.fround(bcValue(qc,degree,u,axis,q,origin));if(!Number.isFinite(value))bcFail('Coordinate exceeds finite float32 display range.');positions[((row+i)*t+frame)*d+axis]=value;}
        }
        for(let axis=0;axis<d;axis++)qc[axis]=qc[degree*3+axis];a=b;
      }
      if(a!==stop-1||controlAt!==endControl)bcFail('Polynomial records do not cover the complete visible run.');
      run++;expectedSegment=endSegment;expectedControl=endControl;
    }
    rowRunStop[i]=run;
  }
  if(run!==rs.count-1||expectedSegment!==ends.count||expectedControl!==controls.shape[0])bcFail('Unexpected temporal records remain.');
  return{kind:'stored-spline',rowStart:row,m,runStarts,rowRunStart,rowRunStop,segmentSeeds,ends,degrees,controls,rs,q,origin,indexBytes};
}


function bcSampler(header,baked,visible,times,shape,samplers){
  const [m,t,d]=shape,hasSpline=samplers.some(Boolean),allSpline=samplers.every(Boolean);
  const kind=allSpline?'stored-spline':hasSpline?'mixed':'linear';
  const contract='Stored Bezier curves for polynomial packets; linear for dense/delta packets. No interpolation across visibility gaps or before organ birth. Error is certified only at original baked sample times.';
  const defaultPositions=new Float32Array(m*d),defaultValid=new Uint8Array(m),qc=new Float64Array(12);
  const result={positions:defaultPositions,valid:defaultValid,time:times[0],lowerFrame:0,upperFrame:0,mode:kind,outOfRange:false};
  function sampleAt(time,outPositions=defaultPositions,outValid=defaultValid){
    bcFinite(time,'playback time');
    if(!(outPositions instanceof Float32Array)||outPositions.length!==m*d||!(outValid instanceof Uint8Array)||outValid.length!==m)bcFail('Playback output buffers have incorrect types or dimensions.');
    outPositions.fill(NaN);outValid.fill(0);result.positions=outPositions;result.valid=outValid;result.time=time;result.lowerFrame=-1;result.upperFrame=-1;result.outOfRange=time<times[0]||time>times[t-1];
    if(result.outOfRange)return result;
    let lo=0,hi=t;
    while(lo<hi){const mid=(lo+hi)>>>1;if(times[mid]<=time)lo=mid+1;else hi=mid;}
    const lower=Math.max(0,lo-1);result.lowerFrame=lower;
    if(time===times[lower]){
      result.upperFrame=lower;
      for(let row=0;row<m;row++)if(visible[row*t+lower]){outValid[row]=1;for(let axis=0;axis<d;axis++)outPositions[row*d+axis]=baked[(row*t+lower)*d+axis];}
      return result;
    }
    const upper=lower+1;result.upperFrame=upper;
    if(upper>=t)return result;
    const fraction=(time-times[lower])/(times[upper]-times[lower]);
    for(let packetIndex=0;packetIndex<header.packets.length;packetIndex++){
      const packet=header.packets[packetIndex],sampler=samplers[packetIndex],rows=packet.shape[0],first=packet.row_start;
      for(let local=0;local<rows;local++){
        const row=first+local;
        if(!visible[row*t+lower]||!visible[row*t+upper])continue;
        if(!sampler){
          for(let axis=0;axis<d;axis++)outPositions[row*d+axis]=Math.fround((1-fraction)*baked[(row*t+lower)*d+axis]+fraction*baked[(row*t+upper)*d+axis]);
        }else{
          // Source runs and segment endpoints are ordered in time inside each
          // original row, even when native grouped records permute track rows.
          let a=sampler.rowRunStart[local],b=sampler.rowRunStop[local];
          while(a<b){const mid=(a+b)>>>1;if(sampler.runStarts[mid]<=lower)a=mid+1;else b=mid;}
          const run=a-1;if(run<sampler.rowRunStart[local])bcFail('Playback interval has no stored visible run.');
          const runFirst=sampler.rs.get(run),runStop=sampler.rs.get(run+1);a=runFirst;b=runStop;
          while(a<b){const mid=(a+b)>>>1;if(sampler.ends.get(mid)<=lower)a=mid+1;else b=mid;}
          const segment=a;if(segment>=runStop)bcFail('Playback interval has no stored polynomial span.');
          const start=segment===runFirst?sampler.runStarts[run]:sampler.ends.get(segment-1),end=sampler.ends.get(segment),degree=sampler.degrees.get(segment),seed=sampler.segmentSeeds[segment];
          const u=(time-times[start])/(times[end]-times[start]);
          for(let h=0;h<=degree;h++)for(let axis=0;axis<d;axis++)qc[h*3+axis]=sampler.controls.get((seed+h)*d+axis);
          for(let axis=0;axis<d;axis++)outPositions[row*d+axis]=Math.fround(bcValue(qc,degree,u,axis,sampler.q,sampler.origin));
        }
        for(let axis=0;axis<d;axis++)if(!Number.isFinite(outPositions[row*d+axis]))bcFail('Interpolated coordinate exceeds finite float32 display range.');
        outValid[row]=1;
      }
    }
    return result;
  }
  return{kind,contract,sampleAt};
}

export async function decodeBrowser(buffer,options={}){
  if(!(buffer instanceof ArrayBuffer))bcFail('Expected an ArrayBuffer browser trajectory bundle.');
  const maxBytes=bcInt(options.maxBytes??BROWSER_CODEC_LIMITS.raw,1024*1024,BROWSER_CODEC_LIMITS.raw,'decompression byte cap');
  const maxDecodedBytes=bcInt(options.maxDecodedBytes??BROWSER_CODEC_LIMITS.decoded,1024*1024,BROWSER_CODEC_LIMITS.decoded,'decoded position byte cap');
  if(buffer.byteLength<12||buffer.byteLength>BROWSER_CODEC_LIMITS.header+maxBytes+65536)bcFail('Compressed browser bundle exceeds the input byte cap.');
  const bytes=new Uint8Array(buffer),view=new DataView(buffer);
  if(String.fromCharCode(...bytes.subarray(0,8))!==BC_MAGIC)bcFail('Not a BTRJ001 compressed trajectory bundle.');
  const length=bcInt(view.getUint32(8,true),2,BROWSER_CODEC_LIMITS.header,'bundle header length');if(12+length>bytes.length)bcFail('Truncated browser bundle.');
  let header;try{header=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(bytes.subarray(12,12+length)));}catch(_){bcFail('Invalid browser bundle JSON.');}
  if(!header||typeof header!=='object'||Array.isArray(header)||header.v!==1||header.compression!=='gzip'||!['float32','float64'].includes(header.source_dtype)||header.display_dtype!=='float32')bcFail('Unsupported browser trajectory schema.');
  const shape=bcShape(header.shape,'field shape'),[m,t,d]=shape;
  if(m*t*d*4>maxDecodedBytes)bcFail('Decoded position buffer exceeds the display byte cap.');
  const rawBytes=bcInt(header.raw_bytes,0,maxBytes,'raw payload bytes');
  if(header.compressed_payload_bytes!==bytes.length-12-length||!Array.isArray(header.packets)||!header.packets.length||header.packets.length>BROWSER_CODEC_LIMITS.packets)bcFail('Invalid compressed payload or packet count.');
  const payload=await bcGunzip(bytes.subarray(12+length),rawBytes);
  if(bcCRC32(payload)!==header.payload_crc32)bcFail('Browser numerical payload checksum differs.');
  const arrays=bcArrays(header,payload),timeArray=bcArray(arrays,'times',[t],['<f8']),times=new Float64Array(t);
  for(let i=0;i<t;i++){times[i]=timeArray.get(i);if(i&&!(times[i]>times[i-1]))bcFail('Source timestamps must be strictly increasing.');}
  const positions=new Float32Array(m*t*d);positions.fill(NaN);const valid=new Uint8Array(m*t);
  let first=0,indexBytes=0;const samplers=[];
  for(let i=0;i<header.packets.length;i++){
    const packet=header.packets[i];if(!packet||packet.row_start!==first||packet.source_dtype!==header.source_dtype)bcFail('Native packet rows must partition original track order.');
    bcFinite(packet.epsilon,'native epsilon');if(packet.epsilon<=0)bcFail('Native epsilon must be positive.');
    const sampler=bcDecodePacket(packet,arrays,times,positions,valid,shape)||null;samplers.push(sampler);indexBytes+=sampler?.indexBytes||0;
    if(indexBytes>BROWSER_CODEC_LIMITS.interpolation)bcFail('Stored-spline interpolation indexes exceed the aggregate byte cap.');first+=packet.shape[0];
    if(i%16===15)await new Promise(resolve=>setTimeout(resolve,0));
  }
  if(first!==m)bcFail('Packet rows do not cover the complete original field.');
  for(let i=0;i<valid.length;i++)if(valid[i])for(let axis=0;axis<d;axis++)if(!Number.isFinite(positions[i*d+axis]))bcFail('Visible reconstructed position is nonfinite.');
  const idArray=bcArray(arrays,'original_ids',[m],['<i4','<i8']),organArray=bcArray(arrays,'organ_ids',[m],['<i4','<i8']);
  const originalIds=new Float64Array(m),organIds=new Int32Array(m),unique=new Set();
  for(let i=0;i<m;i++){const id=bcInt(idArray.get(i),0,Number.MAX_SAFE_INTEGER,'original identity');if(unique.has(id))bcFail('Original track identity is duplicated.');unique.add(id);originalIds[i]=id;organIds[i]=bcInt(organArray.get(i),-2147483648,2147483647,'organ identity');}
  const interpolation=bcSampler(header,positions,valid,times,shape,samplers);
  return{positions,valid,times,organIds,originalIds,shape,metadata:{...(header.metadata||{}),original_ids:Array.from(originalIds),source_dtype:header.source_dtype,display_dtype:'float32',extra_float32_max_error:header.extra_float32_max_error,full_coverage:header.full_coverage,interpolation_kind:interpolation.kind,interpolation_contract:interpolation.contract},packetMethods:header.packets.map(p=>p.native_method),compressedBytes:buffer.byteLength,nativePacketBytes:header.native_packet_bytes,header,sampleAt:interpolation.sampleAt,interpolation:{kind:interpolation.kind,contract:interpolation.contract,index_bytes:indexBytes}};
}

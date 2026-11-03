"""Bounded stream transport adapter to the pinned official MDZ algorithms.

The upstream benchmark computes compressed sizes in memory. Our external C++
transport retains the authored adaptive selection/predictors and serializes every
native batch, method/cluster setting and exact shared first-frame predictor.
It is an author-algorithm adaptation, not the original standalone CLI format.
"""
from __future__ import annotations
import json,math,tempfile,time
from pathlib import Path
from benchmarks.hpez_reference import _Budget,_binary,_work,_inputs,_shape,_run

DEFAULT_WORK_BYTES=256<<20
MAX_STREAM_BYTES=32<<20
AUTHOR_COMMIT="db2eca3ea8ae526ee1328649a1caf1a691b45873"
PROFILES={"adp-batch10":10,"adp-full":0}

def _unpack(blob, max_work_bytes):
    import numpy as np
    from trajectory_codec import container, mesh_archive
    if not isinstance(blob, bytes) or len(blob) > MAX_STREAM_BYTES + (2 << 20):
        raise ValueError("Expected a bounded complete MDZ geometry archive")
    info, descriptors = mesh_archive._layout(blob)
    _, header_size, _ = container.PREFIX.unpack_from(blob)
    header = json.loads(blob[container.PREFIX.size:container.PREFIX.size + header_size])
    m = info["metadata"]
    if (header.get("compression") != "none" or not isinstance(m, dict)
            or m.get("schema") != 1 or m.get("kind") != "mdz-mesh-reference"
            or m.get("dtype") != "<f4" or m.get("full_coverage") is not True
            or m.get("profile") not in PROFILES
            or m.get("batch_size") != PROFILES.get(m.get("profile"))
            or m.get("adaptive_method") != -1 or m.get("block_size") != 128
            or m.get("quantbin_count") != 1024):
        raise ValueError("Unsupported MDZ geometry archive")
    n, t, _ = _shape(m.get("shape"))
    specs = [((t, n), (t, n))] * 3
    if m.get("layout") != "planes-tn":
        raise ValueError("MDZ archive changed scalar-plane ordering")
    if (not isinstance(m.get("binary_sha256"), str) or len(m["binary_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in m["binary_sha256"])
            or not isinstance(m.get("author_commit"), str) or len(m["author_commit"]) != 40
            or any(c not in "0123456789abcdef" for c in m["author_commit"])
            or isinstance(m.get("epsilon"), bool)
            or not isinstance(m.get("epsilon"), (int, float))
            or not math.isfinite(m["epsilon"]) or m["epsilon"] <= 0
            or m.get("scalar_tolerance") != math.nextafter(m["epsilon"] / math.sqrt(3), 0.0)):
        raise ValueError("Malformed MDZ method/quality identity")
    expected = {"topology", "times", *(f"stream{i}" for i in range(len(specs)))}
    if set(descriptors) != expected or descriptors["times"] != ((t,), np.dtype("<f8"), t * 8):
        raise ValueError("MDZ archive array descriptors differ from source identity")
    for name in expected - {"times"}:
        shape, dtype, length = descriptors[name]
        if len(shape) != 1 or dtype != np.uint8 or not 0 < length <= MAX_STREAM_BYTES:
            raise ValueError("MDZ nested streams must be bounded byte vectors")
    raw = info["uncompressed_payload_bytes"]
    if (raw != info["payload_bytes"] or raw > MAX_STREAM_BYTES + (1 << 20)
            or n * t * 3 * 4 * 4 + raw * 4 + (16 << 20) > max_work_bytes):
        raise MemoryError("MDZ archive/output workspace exceeds budget")
    arrays, metadata = container.unpack(blob, max_bytes=raw)
    topology = arrays["topology"].tobytes()
    ti, td = mesh_archive._layout(topology)
    tm = ti["metadata"]
    if (not isinstance(tm, dict) or tm.get("schema") != 1 or tm.get("vertices") != n
            or set(td) != {"triangles"}):
        raise ValueError("Malformed exact MDZ mesh topology")
    shape, dtype, length = td["triangles"]
    if len(shape) != 2 or shape[1] != 3 or not 1 <= shape[0] <= 16384 or dtype != np.dtype("<u4"):
        raise ValueError("Malformed triangle identity in MDZ archive")
    faces, _ = container.unpack(topology, max_bytes=length)
    faces = faces["triangles"]
    if (faces.max() >= n or np.any(faces[:, 0] == faces[:, 1])
            or np.any(faces[:, 1] == faces[:, 2]) or np.any(faces[:, 0] == faces[:, 2])):
        raise ValueError("MDZ archive changed original triangle index domain")
    clock = arrays["times"]
    if not np.all(np.isfinite(clock)) or not np.all(clock[1:] > clock[:-1]):
        raise ValueError("Malformed exact MDZ timestamps")
    return arrays, metadata, faces, specs



def _decode(blob,binary,digest,max_work_bytes,budget):
    import numpy as np
    from trajectory_codec.mesh_archive import MeshRecord
    arrays,m,faces,specs=_unpack(blob,max_work_bytes)
    if digest!=m["binary_sha256"]:raise ValueError("MDZ decoder binary differs from archived identity")
    n,t,_=m["shape"];result=np.empty((n,t,3),np.float32)
    with tempfile.TemporaryDirectory(prefix="mdz-decode-") as temp:
        directory=Path(temp)
        for axis in range(3):
            stream=directory/"stream.mdzp";target=directory/"restored.f32"
            stream.write_bytes(arrays[f"stream{axis}"].tobytes())
            _run([binary,"decode",stream,target],directory,budget,n*t*4)
            if not target.is_file() or target.stat().st_size!=n*t*4:raise ValueError("MDZ decoder output size differs")
            a=np.fromfile(target,dtype="<f4").reshape(t,n)
            if not np.all(np.isfinite(a)):raise ValueError("MDZ decoded nonfinite XYZ")
            result[:,:,axis]=a.T;stream.unlink();target.unlink()
    if _binary(binary)[1]!=digest:raise ValueError("MDZ binary changed during decoding")
    return MeshRecord(result,arrays["times"].copy(),faces.copy(),m)


def decode_archive(blob,*,binary,max_work_bytes=DEFAULT_WORK_BYTES,wall_seconds=88):
    budget=_Budget(wall_seconds);binary,digest=_binary(binary)
    return _decode(blob,binary,digest,_work(max_work_bytes),budget)


def encode_candidate(X,times,triangles,epsilon,*,binary,profile,author_commit=AUTHOR_COMMIT,
                     max_work_bytes=DEFAULT_WORK_BYTES,wall_seconds=88):
    import numpy as np
    from trajectory_codec import api,container,mesh_metrics
    budget=_Budget(wall_seconds);max_work_bytes=_work(max_work_bytes)
    clock,faces,own=_inputs(X,times,triangles,epsilon,max_work_bytes)
    if profile not in PROFILES:raise ValueError("Unknown frozen MDZ profile")
    if not isinstance(author_commit,str) or len(author_commit)!=40 or any(c not in "0123456789abcdef" for c in author_commit):raise ValueError("Expected pinned MDZ author commit")
    binary,digest=_binary(binary);epsilon=float(epsilon);scalar=math.nextafter(epsilon/math.sqrt(3),0.)
    if scalar<=0:raise ValueError("epsilon too small for scalar bound")
    n,t,_=X.shape;arrays={};total=0;started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mdz-encode-") as temp:
        directory=Path(temp)
        for axis in range(3):
            source=directory/"input.f32";target=directory/"stream.mdzp"
            np.ascontiguousarray(X[:,:,axis].T,dtype="<f4").tofile(source)
            _run([binary,"encode",source,target,t,n,format(scalar,".17g"),PROFILES[profile],-1],directory,budget,MAX_STREAM_BYTES-total)
            if not target.is_file() or not 0<target.stat().st_size<=MAX_STREAM_BYTES-total:raise ValueError("MDZ encoder produced no bounded stream")
            payload=target.read_bytes();total+=len(payload);arrays[f"stream{axis}"]=np.frombuffer(payload,np.uint8)
            source.unlink();target.unlink()
    if _binary(binary)[1]!=digest:raise ValueError("MDZ binary changed during encoding")
    topology=container.pack({"triangles":faces},dict(schema=1,vertices=n),compression="zstd")
    if own+(total+len(topology)+clock.nbytes)*4>max_work_bytes:raise MemoryError("MDZ complete archive exceeds workspace")
    arrays.update(times=clock,topology=np.frombuffer(topology,np.uint8))
    metadata=dict(schema=1,kind="mdz-mesh-reference",shape=list(X.shape),dtype="<f4",full_coverage=True,
        layout="planes-tn",profile=profile,batch_size=PROFILES[profile],adaptive_method=-1,block_size=128,quantbin_count=1024,
        author_commit=author_commit,binary_sha256=digest,epsilon=epsilon,scalar_tolerance=scalar,
        method="MDZ authored adaptive algorithm with self-contained transport",external_decoder_required=True,
        seed_scope="Exact first-frame scalar positions are included losslessly when MT uses them; selected methods and cluster levels are transmitted")
    blob=container.pack(arrays,metadata,compression="none");encode_seconds=time.monotonic()-started
    started=time.monotonic();restored=_decode(blob,binary,digest,max_work_bytes,budget);decode_seconds=time.monotonic()-started
    started=time.monotonic()
    if (restored.positions.shape!=X.shape or restored.positions.dtype!=X.dtype or not np.array_equal(restored.times,clock) or not np.array_equal(restored.triangles,faces)):raise ValueError("MDZ archive changed mesh identities")
    quality=api.audit(X,restored.positions,np.ones(X.shape[:2],bool),epsilon)
    if not quality["passed"]:raise ValueError(f"MDZ fresh Euclidean error {quality['max_error']} exceeds epsilon {epsilon}")
    normals=mesh_metrics.compare_mesh(X,restored.positions,faces,times=clock,max_work_bytes=max_work_bytes)
    if normals["max_error"]>epsilon:raise ValueError("MDZ independent mesh audit failed")
    audit_seconds=time.monotonic()-started;budget.remaining()
    metrics=dict(method=metadata["method"],profile=profile,layout="planes-tn",author_commit=author_commit,binary_sha256=digest,
        options=dict(batch_size=PROFILES[profile],method=-1,block_size=128,quantbin_count=1024,scalar_tolerance=scalar),
        complete_bytes=len(blob),author_stream_bytes=total,raw_coordinate_bytes=int(X.nbytes),
        raw_geometry_bytes=int(X.nbytes+clock.nbytes+faces.nbytes),source_shape=list(X.shape),source_dtype=X.dtype.str,
        visible_samples=int(n*t),full_coverage=True,audit_passed=True,epsilon=epsilon,max_error=quality["max_error"],rms_error=quality["rms_error"],
        encode_seconds=encode_seconds,decode_seconds=decode_seconds,audit_seconds=audit_seconds,normal_metrics=normals,
        scalar_error_scope="eps/sqrt(3) absolute per scalar, rounded toward zero; complete XYZ source audit required",
        byte_scope="Complete authored MDZ native batches, selected methods, cluster levels, exact predictor seeds, times, static faces and transport headers",
        prediction_context="Whole original-order scalar planes (T,N), adaptive batch profile frozen on calibration",
        total_including_author_child_cpu_seconds=budget.cpu()-budget.start_cpu)
    metrics.update({k:v for k,v in normals.items() if k.startswith("normal_")})
    return blob,metrics

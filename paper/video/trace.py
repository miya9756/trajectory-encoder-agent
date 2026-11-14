"""Record what the selector did on two real inputs, for the animation."""
import json, os, resource, sys, time
for n in ('OPENBLAS', 'OMP', 'MKL', 'NUMBA', 'NUMEXPR', 'BLIS'):
    os.environ[n + '_NUM_THREADS'] = '1'
resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
import numpy as np
from benchmarks.field_audit import initial_diagonal, source_arrays
from benchmarks.rd_study import MESH_SELECTOR_OPTIONS
W = '/home/mingyang/Documents/Codex/2026-10-27/i-s/work/'
MDZ = W + 'trajectory-next-baselines/mdz-author/build/mdz_transport'
HRTC = W + 'trajectory-next-baselines/hrtc-author/hrtc_binary_io'
cases = json.load(open(W + 'refactor-rd-nov12/fields.json'))
out = {}

def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.generic,)):
        return o.item()
    if isinstance(o, (bytes, np.ndarray)):
        return '<%d bytes>' % len(o)
    return o

for case in cases:
    if case['sample_id'] == 'AJ_Snatch':
        from trajectory_codec.author.reference_mdz_pipeline import encode_candidate
        from trajectory_agent.archive import decode_archive
        v = source_arrays(case); d0 = initial_diagonal(v, case); eps = 5e-4 * d0
        t = time.perf_counter()
        blob, metrics = encode_candidate(v['positions'], v['times'], v['triangles'], eps, binary=MDZ,
                                         max_work_bytes=256 << 20, basis_profile='basis64', **MESH_SELECTOR_OPTIONS)
        t1 = time.perf_counter()
        record = decode_archive(blob, decoder_binaries={'mdz': MDZ}, max_work_bytes=256 << 20)
        t2 = time.perf_counter()
        from trajectory_codec import container
        out['mesh'] = dict(sample=case['sample_id'], shape=list(v['positions'].shape), faces=int(len(v['triangles'])),
                           d0=d0, epsilon=eps, bytes=len(blob), encode_seconds=t1 - t, decode_seconds=t2 - t1,
                           kind=container.packet_info(blob)['metadata'].get('kind'), scope=record.scope,
                           metrics=clean(metrics))
    if case['record_scope'] == 'observed':
        from trajectory_agent.observed import select_field_encoder
        v = source_arrays(case); eps = 0.5
        t = time.perf_counter()
        result = select_field_encoder(v['positions'], v['times'], v['valid'], eps, track_ids=v['track_ids'],
                                      organ_labels=v['organ_labels'], decoder_binaries={'mdz': MDZ, 'hrtc': HRTC},
                                      profile='balanced', objective='plain', batch_tracks=128,
                                      max_work_bytes=256 << 20, wall_seconds=120.0)
        blob, plan = result[0], result[1]
        from trajectory_codec import container
        out['observed'] = dict(sample=case['sample_id'], shape=list(v['positions'].shape), epsilon=eps,
                               visible=int(v['valid'].sum()), bytes=len(blob), seconds=time.perf_counter() - t,
                               kind=container.packet_info(blob)['metadata'].get('kind'), plan=clean(plan))
json.dump(out, open(sys.argv[1], 'w'), indent=1)

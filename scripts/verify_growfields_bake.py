"""Independently replay saved official-model weights against baked particle arrays."""

from pathlib import Path
import argparse, os, resource, sys, json, hashlib, signal

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--source', type=Path, required=True)
p.add_argument('--data', type=Path, required=True)
p.add_argument('--bake', type=Path, required=True)
a = p.parse_args()
for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
resource.setrlimit(resource.RLIMIT_CPU, (30, 35))
signal.alarm(45)
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
sys.path.insert(0, str(a.source))
from growfields.models.siren import SharedContinuousSiren
from growfields.models.integration import _integrate_segment

meta = json.loads((a.bake / 'provenance.json').read_text())
checkpoint = torch.load(a.bake / 'local_growfields_state.pt', map_location='cpu', weights_only=True)
model = SharedContinuousSiren(num_organs=len(meta['births']), **checkpoint['model_kwargs'])
model.load_state_dict(checkpoint['state_dict'])
model.organ_id_remap = checkpoint['organ_id_remap']
model.eval()
X = np.load(a.bake / 'X.npy', allow_pickle=False)
t = np.load(a.bake / 'times.npy', allow_pickle=False)
valid = np.load(a.bake / 'valid.npy', allow_pickle=False)
org = np.load(a.bake / 'organ_ids.npy', allow_pickle=False)
assert (
    X.dtype == np.float32
    and valid.dtype == bool
    and t.dtype == np.float64
    and np.all(np.diff(t) > 0)
)
assert (
    X.shape[:2] == valid.shape
    and X.shape[2] == 3
    and org.shape == (len(X),)
    and np.isnan(X[~valid]).all()
    and np.isfinite(X[valid]).all()
)
replayed = np.full(X.shape, np.nan, np.float32)
cover = np.zeros(valid.shape, bool)
for info in meta['births']:
    oid = info['organ']
    n = meta['normalization_transforms'][str(oid)]
    center = np.array(n['center'])
    R = np.array(n['rotation'])
    minimum = np.array(n['minimum'])
    scale = n['scale']
    path = next(a.data.glob(f'*_D{info["first_day"]:02d}.ply'))
    with path.open('rb') as f:
        while f.readline().strip() != b'end_header':
            pass
        raw = np.fromfile(
            f,
            dtype=np.dtype(
                [
                    ('x', '<f8'),
                    ('y', '<f8'),
                    ('z', '<f8'),
                    ('nx', '<f4'),
                    ('ny', '<f4'),
                    ('nz', '<f4'),
                    ('organ_label', '<i4'),
                    ('is_leaf_tip', 'u1'),
                ]
            ),
        )
    xyz = np.column_stack([raw[k] for k in ('x', 'y', 'z')])[raw['organ_label'] == oid]
    seeds = (((xyz - center) @ R.T)[info['seed_scan_rows']] - minimum) / scale * 2 - 1
    pts = torch.tensor(seeds, dtype=torch.float32)
    indices = np.flatnonzero((t >= info['first_day']) & (t <= info['last_day']))
    span = info['last_day'] - info['first_day']
    r = slice(info['row_start'], info['row_stop'])
    with torch.no_grad():
        for index in indices:
            if index != indices[0]:
                pts, _ = _integrate_segment(
                    model,
                    pts,
                    int(index - 1),
                    int(index),
                    lambda k: (t[k] - info['first_day']) / span,
                    lambda k: (t[k + 1] - t[k]) / span,
                    use_odeint=False,
                    use_adjoint=False,
                    organ_id=oid,
                    n_substeps=1,
                )
            replayed[r, index] = (((pts.numpy() + 1) * scale / 2 + minimum) @ R + center).astype(
                np.float32
            )
            cover[r, index] = True
    assert np.all(org[r] == oid)
assert np.array_equal(cover, valid)
assert np.array_equal(replayed[valid], X[valid])
for name, h in meta['official_code_sha256'].items():
    assert hashlib.sha256((a.source / name).read_bytes()).hexdigest() == h
for name, h in meta['artifact_sha256'].items():
    assert hashlib.sha256((a.bake / name).read_bytes()).hexdigest() == h
result = dict(
    status='pass',
    exact_saved_model_replay=True,
    visible_positions=int(valid.sum()),
    shape=list(X.shape),
    maximum_replay_difference=0.0,
    birth_masks_and_organ_ids_verified=True,
    all_official_code_and_artifact_hashes_match=True,
    unit_interpretation=meta['coordinate_units'],
)
(a.bake / 'independent-replay-audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))

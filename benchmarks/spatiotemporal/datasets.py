"""Reuse frozen calibration; prepare a genuinely new filename-hash holdout.

No downloads, images, depths, or content-based filtering. Raw third-party arrays
remain local and are never package/report assets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from benchmarks.trajectory import datasets as original

Case = original.Case
DEFAULT_ROOTS = original.DEFAULT_ROOTS
DEFAULT_PRIOR_DATA = Path(
    '/home/mingyang/Documents/Codex/2026-10-27/i-s/work/trajectory-codec/data'
)
_original_synthetics = original.synthetic_cases
_original_million = original.iter_million
RULE = (
    'Direct files only; ascending SHA256(UTF8(dataset+"/"+filename)); reuse old6 calibration. '
    'New Kubric ranks[521:527] exclude prior3cal+6held+512million; 3D ranks[3:5] exclude '
    'prior1cal+2held. No content/motion/success filtering.'
)


def build_selection(prior_data=DEFAULT_PRIOR_DATA, roots=None):
    prior_data = Path(prior_data)
    roots = DEFAULT_ROOTS if roots is None else roots
    prior_path = prior_data / 'selection-frozen.json'
    prior = json.loads(prior_path.read_text())
    selected = {}
    for dataset, root in roots.items():
        suffix = '*.npy' if dataset == 'kubric' else '*.npz'
        names = sorted(
            (p.name for p in Path(root).glob(suffix)),
            key=lambda name: hashlib.sha256(f'{dataset}/{name}'.encode()).hexdigest(),
        )
        old = prior['datasets'][dataset]
        excluded = old['calibration'] + old['heldout'] + old['million']
        first, count = (521, 6) if dataset == 'kubric' else (3, 2)
        if len(names) < first + count or set(excluded) != set(names[:first]):
            raise ValueError(f'Prior inventory/selection mismatch for {dataset}')
        selected[dataset] = dict(
            inventory_count=len(names),
            calibration=old['calibration'],
            prior_calibration=old['calibration'],
            prior_heldout=old['heldout'],
            prior_million=old['million'],
            heldout_rank_start_zero_based=first,
            heldout=names[first : first + count],
        )
    return dict(
        selection_version=1,
        rule=RULE,
        prior_selection_sha256=original.sha256_file(prior_path),
        datasets=selected,
    )


def freeze_selection(data_dir, prior_data=DEFAULT_PRIOR_DATA, roots=None):
    path = Path(data_dir) / 'selection-frozen.json'
    selected = build_selection(prior_data, roots)
    if path.exists():
        if json.loads(path.read_text()) != selected:
            raise ValueError('New holdout selection was already frozen and differs')
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(selected, indent=2) + '\n')
    return selected


def prepare(data_dir, prior_data=DEFAULT_PRIOR_DATA, roots=None):
    data_dir, prior_data = Path(data_dir), Path(prior_data)
    roots = DEFAULT_ROOTS if roots is None else roots
    selected = freeze_selection(data_dir, prior_data, roots)
    previous = json.loads((prior_data / 'manifest.json').read_text())
    records = []
    for dataset, source_root in roots.items():
        for filename in selected['datasets'][dataset]['calibration']:
            match = [
                r
                for r in previous['cases']
                if r['dataset'] == dataset
                and r['split'] == 'calibration'
                and r['source_filename'] == filename
            ]
            if len(match) != 1:
                raise ValueError('Prior calibration identity missing or duplicated')
            old = match[0]
            source = prior_data / old['prepared_file']
            # Byte-copy the already explicit reference; do not cast it again.
            case = original.read_case(source)
            prepared = Path('calibration') / source.name
            (data_dir / prepared).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, data_dir / prepared)
            records.append(
                dict(
                    old,
                    prepared_file=str(prepared),
                    reused_original_calibration=True,
                    prepared_sha256=original.sha256_file(data_dir / prepared),
                )
            )
        for filename in selected['datasets'][dataset]['heldout']:
            case = original._numeric_case(Path(source_root) / filename, dataset, 'heldout')
            prepared = Path('heldout') / (case.name + '.npz')
            original.save_case(case, data_dir / prepared)
            records.append(
                dict(
                    name=case.name,
                    dataset=dataset,
                    split='heldout',
                    units=case.units,
                    tolerances=case.tolerances,
                    prepared_file=str(prepared),
                    prepared_sha256=original.sha256_file(data_dir / prepared),
                    reused_original_calibration=False,
                    **case.metadata,
                )
            )
    old_quality = {r['source_sha256'] for r in previous['cases']}
    old_million = {r['source_sha256'] for r in previous['million_scale']['sources']}
    new_hashes = [r['source_sha256'] for r in records if r['split'] == 'heldout']
    if len(set(new_hashes)) != len(new_hashes) or set(new_hashes) & (old_quality | old_million):
        raise ValueError('New held-out source bytes overlap prior quality or scale data')
    manifest = dict(
        version=1,
        experiment='spatiotemporal-new-holdout',
        selection_frozen_sha256=original.sha256_file(data_dir / 'selection-frozen.json'),
        prior_data_directory=str(prior_data.resolve()),
        prior_manifest_sha256=original.sha256_file(prior_data / 'manifest.json'),
        selection=selected,
        cases=records,
        source_hash_disjointness=dict(
            new_holdout_unique=True,
            new_holdout_vs_prior_quality=True,
            new_holdout_vs_prior_million=True,
        ),
        million_scale=previous['million_scale'],
        reference_policy=previous['reference_policy'],
        holdout_policy='New source IDs remain unseen by all codec evaluations until frozen calibration options are written.',
        redistribution='Do not redistribute prepared real NPZ files; only identities, code, and results.',
    )
    (data_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def load_cases(data_dir, split='heldout'):
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / 'manifest.json').read_text())
    for record in manifest['cases']:
        if record['split'] != split:
            continue
        path = data_dir / record['prepared_file']
        if original.sha256_file(path) != record['prepared_sha256']:
            raise ValueError(f'Prepared source bytes changed: {path}')
        yield original.read_case(path)


def iter_million(data_dir, roots=None, verify_hash=True):
    """The identical previous 512 clips, kept separate from the new holdout."""
    manifest = json.loads((Path(data_dir) / 'manifest.json').read_text())
    for case in _original_million(Path(manifest['prior_data_directory']), roots, verify_hash):
        yield case


def synthetic_cases(seed=20261102, tracks=128, frames=96):
    """Diagnostics only: controlled coherence, affine fields, objects and gaps."""
    yield from _original_synthetics(seed=seed, tracks=tracks, frames=frames)
    rng = np.random.default_rng(seed)
    times = np.r_[0.0, np.cumsum(rng.uniform(0.5, 1.5, frames - 1))]
    u = times / times[-1]
    t = u[None, :, None]
    seeds = rng.uniform(-1, 1, (tracks, 1, 3))
    shared = np.concatenate(
        (0.3 * np.sin(2 * np.pi * t), 0.2 * np.cos(2 * np.pi * t), 0.4 * t), axis=2
    )
    # An affine displacement field whose coefficients vary smoothly with time.
    affine = seeds + shared + seeds[:, :, ::-1] * 0.2 * np.sin(np.pi * t)
    groups = np.arange(tracks) % 4
    group_motion = np.stack(
        [
            np.column_stack(
                (
                    0.3 * np.sin((k + 1) * np.pi * u),
                    0.15 * np.cos((k + 1) * np.pi * u),
                    0.1 * (k + 1) * u,
                )
            )
            for k in range(4)
        ]
    )
    objects = seeds + group_motion[groups]
    values = {
        'affine_field': affine,
        'four_objects': objects,
        'independent_oscillations': seeds
        + 0.2
        * np.sin(
            2 * np.pi * t * rng.uniform(1, 9, (tracks, 1, 3))
            + rng.uniform(-np.pi, np.pi, (tracks, 1, 3))
        ),
        'object_crossings_gaps': objects + 0.0005 * rng.normal(size=(tracks, frames, 3)),
    }
    for name, X in values.items():
        valid = np.ones((tracks, frames), bool)
        if name == 'object_crossings_gaps':
            valid[::3, frames // 4 : frames // 2] = False
            valid[1::4, frames // 2 : 3 * frames // 4] = False
            valid[0] = False
            if tracks > 1:
                valid[1] = False
                valid[1, frames // 2] = True
        yield Case(
            'synthetic-' + name,
            np.ascontiguousarray(X, dtype=np.float32),
            times.copy(),
            valid,
            'units',
            (0.001, 0.01, 0.05),
            'synthetic',
            'synthetic',
            dict(
                generator_seed=seed,
                generator_case=name,
                not_real_data_headline=True,
                time_units='irregular synthetic time',
            ),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--prior-data', type=Path, default=DEFAULT_PRIOR_DATA)
    for name, default in DEFAULT_ROOTS.items():
        parser.add_argument('--' + name + '-root', type=Path, default=default)
    args = parser.parse_args(argv)
    roots = {name: getattr(args, name + '_root') for name in DEFAULT_ROOTS}
    manifest = prepare(args.data_dir, args.prior_data, roots)
    print(
        json.dumps(
            dict(
                manifest=str(args.data_dir / 'manifest.json'),
                source_hash_disjointness=manifest['source_hash_disjointness'],
                calibration_cases=sum(r['split'] == 'calibration' for r in manifest['cases']),
                new_heldout_cases=sum(r['split'] == 'heldout' for r in manifest['cases']),
            ),
            indent=2,
        )
    )


if __name__ == '__main__':
    main()

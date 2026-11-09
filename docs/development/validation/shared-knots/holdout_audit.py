"""Bounded, metadata-only holdout selection; never imports numerical modules."""
from pathlib import Path
import ast
import gzip
import hashlib
import json
import os
import resource
import signal
import struct
import subprocess
import time
import zipfile

BASE = Path(__file__).resolve().parents[1]
WORK = BASE.parent
REPO = Path('/media/disk2/repos/trajectory-encoder-agent')
DATA = Path('/media/disk1/datasets/DeformingThings4D')
LIMIT = 16 << 20
SCANNED_BYTES_CAP = 2 << 30
DECODED_ZIP_CAP = 128 << 20
PRUNE = {'project', 'product', 'measurement', 'checkout', 'source', 'site',
         'site-final', 'site-check', '.git', '__pycache__', 'node_modules',
         'numba-cache', 'draco-author', 'author', 'external', 'build', '.venv'}
ROUND_KEYS = ('trajectory', 'cloth', 'spatiotemporal', 'baseline', 'architecture',
              'performance', 'mesh-sequence', 'selector', 'cross-dataset',
              'matched-three', 'allocation', 'rd-three', 'shipped', 'readme')
RECIPE = dict(
    status='frozen-before-coordinate-decoding-and-compression',
    scope='Four subject-disjoint full DT4D fields selected from metadata only',
    roots=['animals', 'humanoids'], min_frames=60, max_frames=256,
    max_vertices=4096, max_triangles=16384, max_vertex_frames=1048576,
    exact_source_length_required=True,
    exclude='Every prior prepared/measured source ID, source SHA, and humanoid subject prefix found in retained structured trajectory experiment metadata',
    selection='Sort eligible unseen humanoid subject prefixes by Unicode codepoint order; take first four; choose shortest complete animation per subject, breaking frame-count ties by animation ID. No coordinate values or compression outcomes participate.',
    preserve='All original vertices, frames, triangle indices/winding and float32 base-plus-offset semantics; no cropping, subsampling, simplification or track removal',
    clock='Exact float64 original frame indices 0..T-1; .anime format has no physical fps/timestamps',
    limitation='Unseen means absent from retained structured experiments in this project/workspace, with conservative subject exclusion; not proof of never being inspected in an unrecorded external activity.')

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def dump(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')

def main():
    began = time.monotonic()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (90, 90))
    signal.alarm(120)
    recipe_path = BASE/'holdout-selection-recipe.json'
    if recipe_path.exists():
        assert json.loads(recipe_path.read_text()) == RECIPE
    else:
        dump(recipe_path, RECIPE)

    # Only the twelve-byte .anime headers are interpreted here.
    headers = []
    for group in RECIPE['roots']:
        for path in sorted((DATA/group).glob('*/*.anime')):
            assert path.is_file() and not path.is_symlink()
            with path.open('rb') as stream:
                header = stream.read(12)
            if len(header) != 12:
                raise ValueError('Truncated animation header: ' + str(path))
            frames, vertices, faces = struct.unpack('<iii', header)
            size = path.stat().st_size
            exact = (frames > 0 and vertices > 0 and faces > 0 and
                     size == 12 + frames*vertices*12 + faces*12)
            eligible = (exact and RECIPE['min_frames'] <= frames <= RECIPE['max_frames']
                        and vertices <= RECIPE['max_vertices'] and faces <= RECIPE['max_triangles']
                        and frames*vertices <= RECIPE['max_vertex_frames'])
            headers.append(dict(group=group, id=path.stem, path=str(path),
                frames=frames, vertices=vertices, triangles=faces,
                source_bytes=size, exact_size=exact, header_eligible=eligible))
    assert len(headers) < 10000
    by_id = {row['id']: row for row in headers}
    all_ids = set(by_id)
    used = {}
    used_shas = set()
    witnesses = []
    skipped = []
    seen_contents = set()
    total_bytes = 0
    zip_decoded = 0

    def add(identifier, location, reason, raw_sha=None):
        if not identifier or identifier not in all_ids:
            return
        used.setdefault(identifier, set()).add((location, reason))
        if isinstance(raw_sha, str) and len(raw_sha) == 64:
            used_shas.add(raw_sha)

    def walk(value, location, context=''):
        if isinstance(value, dict):
            source = value.get('source_anime_path')
            if isinstance(source, str):
                add(Path(source).stem, location, 'explicit prepared source_anime_path', value.get('source_anime_sha256'))
            source = value.get('source_path')
            if isinstance(source, str) and source.endswith('.anime'):
                add(Path(source).stem, location, 'explicit source_path', value.get('source_sha256'))
            identifier = value.get('id')
            if isinstance(identifier, str) and isinstance(value.get('positions_path'), str):
                add(identifier, location, 'prepared positions_path')
            if context in {'selected', 'samples', 'fields', 'source_samples'}:
                for key in ('path', 'source', 'source_path'):
                    candidate = value.get(key)
                    if isinstance(candidate, str) and candidate.endswith('.anime'):
                        add(Path(candidate).stem, location, 'selected/prepared animation', value.get('source_sha256'))
                if isinstance(identifier, str) and ('shape' in value or 'source_sha256' in value):
                    add(identifier, location, 'selected/prepared full-field ID', value.get('source_sha256'))
            # Case rows and requests are conservative use evidence even if fitting failed.
            if any(k in value for k in ('epsilon', 'epsilon_ratio', 'method', 'phase', 'request')):
                for key in ('sample_id', 'sample', 'field_id'):
                    candidate = value.get(key)
                    if isinstance(candidate, str):
                        add(candidate, location, 'case/request source ID')
            for key, child in value.items():
                walk(child, location, key)
        elif isinstance(value, list):
            for child in value:
                walk(child, location, context)

    def inspect(data, location):
        if not (b'.anime' in data or b'DT4D' in data or b'dt4d' in data or b'DeformingThings4D' in data):
            return
        try:
            value = json.loads(data)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError('Retained scientific JSON failed parsing: ' + location) from exc
        walk(value, location)

    paths = []
    for top in sorted(WORK.iterdir()):
        if not top.is_dir() or top == BASE or not any(k in top.name for k in ROUND_KEYS):
            continue
        for directory, dirs, names in os.walk(top):
            dirs[:] = sorted(d for d in dirs if d not in PRUNE and not d.startswith('portable'))
            for name in sorted(names):
                if name.endswith(('.json', '.json.gz')):
                    paths.append(Path(directory)/name)
    tracked = subprocess.check_output(['git', '-C', str(REPO), 'ls-files', '-z']).decode().split('\0')
    for name in tracked:
        if name.endswith(('.json', '.json.gz', '.zip')):
            paths.append(REPO/name)
    assert len(paths) < 40000
    for path in sorted(set(paths)):
        size = path.stat().st_size
        if size > LIMIT:
            skipped.append(dict(path=str(path), bytes=size, reason='above per-file metadata cap'))
            continue
        data = path.read_bytes()
        total_bytes += len(data)
        if total_bytes > SCANNED_BYTES_CAP:
            raise MemoryError('Retained scientific metadata exceeded declared total byte cap')
        digest = sha_bytes(data)
        if digest in seen_contents:
            continue
        seen_contents.add(digest)
        witnesses.append(dict(path=str(path), bytes=size, sha256=digest))
        if path.name.endswith('.zip'):
            with zipfile.ZipFile(path) as archive:
                infos = [i for i in archive.infolist() if i.filename.endswith('.json')]
                assert len(infos) < 20000, (str(path), len(infos))
                for info in infos:
                    if info.file_size > LIMIT:
                        raise MemoryError('Oversize archived scientific JSON: ' + str(path) + ':' + info.filename)
                    zip_decoded += info.file_size
                    if zip_decoded > DECODED_ZIP_CAP:
                        raise MemoryError('Archived metadata exceeds declared decompression cap')
                    inspect(archive.read(info), str(path) + ':' + info.filename)
        elif path.name.endswith('.gz'):
            with gzip.open(path, 'rb') as stream:
                unpacked = stream.read(LIMIT + 1)
            if len(unpacked) > LIMIT:
                raise MemoryError('Oversize compressed JSON: ' + str(path))
            inspect(unpacked, str(path))
        else:
            inspect(data, str(path))

    prior_subjects = {i.split('_', 1)[0] for i in used if by_id[i]['group'] == 'humanoids'}
    eligible = [r for r in headers if r['header_eligible'] and r['group'] == 'humanoids'
                and r['id'] not in used and r['id'].split('_', 1)[0] not in prior_subjects]
    subjects = sorted({r['id'].split('_', 1)[0] for r in eligible})
    if len(subjects) < 4:
        raise ValueError('Not enough certified unseen eligible subjects')
    selected = []
    for subject in subjects[:4]:
        row = min((r for r in eligible if r['id'].split('_', 1)[0] == subject),
                  key=lambda r: (r['frames'], r['id']))
        raw_sha = sha_file(row['path'])
        assert raw_sha not in used_shas, row['id']
        selected.append(dict(row, subject=subject, source_sha256=raw_sha,
            dtype='<f4', shape=[row['vertices'], row['frames'], 3],
            split='evaluation', corpus='dt4d', all_vertices_and_frames_retained=True,
            unseen_basis='Absent prior ID/SHA; no prior recorded preparation or case for subject prefix'))

    receipt = dict(schema=1, status='pass', recipe=RECIPE,
        recipe_sha256=sha_file(recipe_path), dataset_root=str(DATA),
        metadata_scope='All retained structured JSON scientific output/request/preparation records from trajectory-related workspace rounds (excluding code checkout clones and portable duplicates), plus actual repository tracked JSON/GZ and JSON entries of tracked ZIP evidence',
        metadata_pruned_directory_names=sorted(PRUNE),
        metadata_paths_examined=len(set(paths)), distinct_metadata_contents=len(witnesses),
        metadata_bytes_read=total_bytes, archived_json_bytes_read=zip_decoded,
        metadata_witnesses=witnesses, metadata_skipped=skipped,
        previous_prepared_or_measured_ids=sorted(used),
        previous_humanoid_subjects=sorted(prior_subjects), previous_source_sha256=sorted(used_shas),
        previous_use_witnesses={k:[dict(path=p,reason=why) for p,why in sorted(v)] for k,v in sorted(used.items())},
        header_inventory_count=len(headers), header_eligible_count=sum(r['header_eligible'] for r in headers),
        header_inventory=headers, selected=selected,
        source_documentation={str(DATA/name):sha_file(DATA/name) for name in ('readme.txt','sdk.py')},
        geometry_arrays_loaded=False, compression_results_used_for_selection=False,
        numerical_imports=[], numerical_fits=0, one_cpu=True, address_space_bytes=256<<20,
        cpu_limit_seconds=90, wall_limit_seconds=120, elapsed_seconds=time.monotonic()-began,
        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if skipped:
        raise ValueError('Unreviewed oversize metadata prevents a complete exclusion claim: ' + str(skipped))
    dump(BASE/'validation/holdout-audit.json', receipt)
    plan = dict(schema=1, status='frozen-before-coordinate-decoding-and-compression',
                recipe=RECIPE, recipe_sha256=receipt['recipe_sha256'],
                audit_sha256=sha_file(BASE/'validation/holdout-audit.json'),
                selected=selected, dataset=dict(name='DeformingThings4D', source_root=str(DATA),
                citation='Li et al., 4DComplete: Non-Rigid Motion Estimation Beyond the Observable Surface, ICCV2021',
                source_identity='Existing local release; exact .anime SHA256 identities define the held-out inputs',
                preparation='Float32 initial coordinates plus each independent float32 displacement; retain source vertex/face order and all frames'))
    dump(BASE/'holdout-plan.json', plan)
    print(json.dumps(dict(status='pass', metadata_paths=len(set(paths)),
        old_ids=sorted(used), old_subjects=sorted(prior_subjects),
        selected=[{k:r[k] for k in ('id','frames','vertices','triangles','source_sha256')} for r in selected],
        elapsed_seconds=receipt['elapsed_seconds'], max_rss_mib=receipt['max_rss_mib']), indent=2))

if __name__ == '__main__':
    main()

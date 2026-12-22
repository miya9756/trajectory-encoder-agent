"""Gather the memory probes and the three selections into docs/benchmarks/4ever-scenes/memory/."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from trajectory_codec.primitives import fever4d, stream_archive

PROBES = Path(sys.argv[1])  # the scratch directory with the probe logs
RUNS = Path(sys.argv[2])  # the directory of the three selections
OUT = Path('docs/benchmarks/4ever-scenes/memory')
DATA = Path(os.path.expanduser('~/4ever-compression/data'))
MIB = 2**20

SCENES = dict(coffee_martini='coffee', bike_1='bike1', flames='flames', face_paint_1='face1')
VERSIONS = dict(
    before=('_probe', 'three distance matrices per chunk and the joined codes (the code of 15d810c), 2 k-means iterations'),
    buffer=('_buffer', 'one distance buffer, the joined codes, 5 k-means iterations'),
    inplace=('_inplace', 'one distance buffer and the codes scaled in place (the code measured below), 5 k-means iterations'),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lines(path):
    rows = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if 'stage' in row:
            rows.append(row)
    return rows


OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'probes').mkdir(exist_ok=True)
(OUT / 'scripts').mkdir(exist_ok=True)
for name in ('probe.py', 'fine.py', 'collect.py'):
    shutil.copy(PROBES / name, OUT / 'scripts' / name)
shutil.copy(PROBES / 'fine_coffee.jsonl', OUT / 'probes' / 'fine_coffee_martini.jsonl')

scenes = {}
for slug, short in SCENES.items():
    source = (DATA / (slug + '.4ever')).read_bytes()
    h = fever4d.parse(source)[0]
    entry = dict(
        primitives=h['n'],
        source_bytes=len(source),
        source_sha256=hashlib.sha256(source).hexdigest(),
        estimate_mib={
            'exact': round(stream_archive.workspace(h['n'], h['levels'], sh='palette', palette_size=65536,
                                                    source_bytes=len(source))['total'] / MIB, 1),
            'position bound': round(stream_archive.workspace(h['n'], h['levels'], sh='palette', palette_size=65536,
                                                             source_bytes=len(source), position_bound=True)['total'] / MIB, 1),
        },
        peak_resident_mib={},
        largest_live_numpy_mib={},
    )
    for version, (suffix, _) in VERSIONS.items():
        log = PROBES / (short + suffix + '.jsonl')
        if not log.exists():
            continue
        rows = lines(log)
        if rows[-1]['stage'] != 're-audited':
            raise SystemExit('%s did not finish' % log)
        shutil.copy(log, OUT / 'probes' / ('%s_%s.jsonl' % (slug, version)))
        palette = max(r['peak_mib'] for r in rows if r['stage'] in ('palette', 'prepared'))
        entry['peak_resident_mib'][version] = dict(
            after_shared_stage=palette,
            whole_selection=rows[-1]['peak_mib'],
        )
        entry['largest_live_numpy_mib'][version] = dict(
            shared_stage=max(r['traced_peak_mib'] for r in rows if r['stage'] in ('palette', 'prepared')),
            candidate=max(r['traced_peak_mib'] for r in rows if r['stage'] in ('encoded', 'decoded', 'audited')),
        )
    scenes[slug] = entry

selections = {}
for name in sorted(p.name[:-len('.stdout')] for p in RUNS.glob('*.stdout')):
    summary = json.loads((RUNS / (name + '.stdout')).read_text())
    decision = json.loads((RUNS / (name + '.4evs.run') / 'decision.json').read_text())
    selections[name] = dict(
        command=(RUNS / (name + '.command')).read_text().strip(),
        status=summary['status'],
        contract_id=summary['contract_id'],
        archive_bytes=summary['output']['bytes'],
        archive_sha256=summary['output']['sha256'],
        source_sha256=summary['input']['sha256'],
        elapsed_seconds=round(summary['elapsed_seconds'], 1),
        shared_stage_seconds=round(decision['shared']['seconds'], 1),
        peak_resident_mib=round(summary['peak_rss_mib'], 1),
        peak_resident_bytes=int(summary['peak_rss_mib'] * MIB),
        estimated_workspace_bytes=decision['limits']['estimated_workspace_bytes'],
        estimated_workspace_mib=round(decision['limits']['estimated_workspace_bytes'] / MIB, 1),
        positions=summary['positions'],
        source_code_sha256=decision['source_code_sha256'],
    )
    shutil.copy(RUNS / (name + '.4evs.run') / 'decision.json', OUT / ('decision_%s.json' % name))

record = dict(
    what='Peak resident memory of a primitives selection against the workspace estimate made before it starts, '
    'before and after the k-means palette fit was changed to write its distances into one buffer and to scale '
    'the codes in place (same arithmetic, same bytes).',
    machine='Apple M2, 24 GB, macOS; one core, one numerical thread; no address-space cap on this platform',
    probes=dict(
        how='scripts/probe.py SOURCE ITERATIONS: one candidate (morton) through prepare, encode, decode, audit '
        'and a second decode and audit; peak resident memory from getrusage and the largest live numpy buffers '
        'from tracemalloc after each stage. Two probes ran at once.',
        versions={k: v[1] for k, v in VERSIONS.items()},
        note='The estimate line inside each probe log is that of the code at the time of the probe; '
        'estimate_mib below is that of the code measured here.',
        scenes=scenes,
    ),
    fine='scripts/fine.py traces resident memory through one palette iteration on Coffee Martini; it located '
    'the 514 MiB rise of the joined codes (two temporary float copies of every code) that the in-place '
    'scaling removed.',
    selections=dict(
        how='trajectory compress SCENE.4ever --allow-reorder (profile fast, default limits), one at a time, '
        'nothing else running; peak_rss_mib and the decision as the command wrote them.',
        runs=selections,
    ),
    scripts_sha256={name: sha(OUT / 'scripts' / name) for name in ('probe.py', 'fine.py', 'collect.py')},
)
(OUT / 'summary.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(scenes=scenes, selections={k: {a: b for a, b in v.items() if a not in ('source_code_sha256', 'positions')} for k, v in selections.items()}), indent=1))

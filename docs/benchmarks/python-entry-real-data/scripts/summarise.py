"""Write ../summary.json from ../results/*.json: one row per checked input."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
results = {p.stem: json.loads(p.read_text()) for p in sorted((HERE / 'results').glob('*.json'))}
PAIRS = dict(
    stream=('stream', 'command line', 'dyn3dgs basketball foreground'),
    observed_tiled=('observed_tiled_direct', 'tiled_field.select_tiled_field', 'dyn3dgs basketball foreground'),
    mesh_staged=('mesh_staged', 'command line', 'AMA D_bouncing.p0'),
    mesh_native=('mesh_native', 'command line', 'AMA D_bouncing.p0'),
    sequence=('sequence', 'command line', 'AMA D_bouncing.p0'),
    mesh_tiled=('mesh_tiled_direct', 'tiled_mesh.select_tiled_mesh', 'Sumner camel-gallop, three ranges joined'),
    splats=('splats_cli', 'command line', 'D-NeRF hellwarrior, tri-planes export'),
)
rows = []
for job, (other, kind, source) in PAIRS.items():
    mine, theirs = results[job], results[other]
    python = mine['python']
    reference = theirs.get('direct') or theirs.get('reference')
    epsilon = mine['epsilon']
    audit = python['audit_max_error']
    rows.append(
        dict(
            job=job,
            input=source,
            shape=mine['shape'],
            epsilon=epsilon,
            scope=python['scope'],
            selector=python['selector'],
            python_bytes=python['bytes'],
            python_sha256=python['sha256'],
            reference=kind,
            reference_bytes=reference['bytes'],
            same_bytes=python['sha256'] == reference['sha256'],
            winner=python['winner'],
            audit_over_epsilon=(
                {k: v / epsilon[k] for k, v in audit.items()}
                if isinstance(audit, dict)
                else audit / epsilon
            ),
            # The selector's own audit minus this one: zero, or a last-place rounding.
            reported_minus_audit=(
                {k: python['reported_max_error'][k] - v for k, v in audit.items()}
                if isinstance(audit, dict)
                else python['reported_max_error'] - audit
            ),
            python_seconds=round(python['seconds'], 1),
            reference_seconds=round(reference['seconds'], 1),
            decode_seconds=round(python['decode_seconds'], 1),
        )
    )
codes = {r['code'] for r in results.values()}
summary = dict(
    schema='python-entry-real-data-v1',
    what=(
        'trajectory_agent.compress and decode on one real input per scope, each against the command '
        'line on the same files or, where only the Python call tiles, against the tiled selector '
        'called directly; every Python file decoded afresh with decode and audited against every '
        'source position. epsilon is 1e-3 of the sequence scale for the point fields and meshes, and '
        'the recorded bounds of the gallery export for the Gaussian scene.'
    ),
    inputs_seen_before=(
        'Every input was measured in November or December; this checks the calls and is not a new '
        'or held-out measurement of the encoders.'
    ),
    code=sorted(codes),
    resources='One job per pinned CPU (0-7), one numerical thread, hard memory caps (scripts/run.sh).',
    not_covered='primitives: no real 4EVER scene is on this machine.',
    rows=rows,
)
(HERE / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
print(json.dumps([(r['job'], r['python_bytes'], r['same_bytes'], r['reported_minus_audit']) for r in rows]))

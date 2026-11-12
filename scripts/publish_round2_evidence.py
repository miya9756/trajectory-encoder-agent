#!/usr/bin/env python3
"""Publish bounded report/provenance files, never source arrays or author binaries."""

from __future__ import annotations
import argparse, gzip, hashlib, json
from pathlib import Path

AUTHOR_FILES = {
    'pfpl': ('author_manifest.json', 'build_manifest.json', 'source_manifest.json', 'build-0.log'),
    'sperr': (
        'author_manifest.json',
        'build_manifest.json',
        'source_manifest.json',
        'cli11_manifest.json',
        'build-0.log',
        'build-1.log',
    ),
    'mixpiece': (
        'author_manifest.json',
        'source-provenance.json',
        'dependency-provenance.json',
        'source-identity-check.json',
        'build-provenance.json',
        'compile.log',
        'adapter-smoke.json',
        'adapter-smoke.log',
        'mock-test-proof.json',
        'mock-tests.log',
        'adapter-smoke-initial-runtime-reservation.log',
        'adapter-smoke-initial-native-extraction.log',
    ),
    'bbsolver': (
        'author_manifest.json',
        'build-provenance.json',
        'build.log',
        'fetch-ledger.json',
        'replay-build-provenance.json',
        'replay-build.log',
        'source-sha256.json',
        'synthetic-smoke.json',
    ),
}
MAX_FILE_BYTES = 8 << 20


def digest(data):
    return hashlib.sha256(data).hexdigest()


def publish(experiment, out):
    if out.exists() and any(out.iterdir()):
        raise ValueError('Evidence output must be new/empty')
    out.mkdir(parents=True, exist_ok=True)
    records = []

    def copy(source, target, scope, compress=True):
        if not source.is_file() or source.stat().st_size > MAX_FILE_BYTES:
            raise ValueError('Missing/oversized report: ' + str(source))
        raw = source.read_bytes()
        stored = gzip.compress(raw, mtime=0) if compress else raw
        destination = out / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(stored)
        records.append(
            dict(
                path=target,
                scope=scope,
                raw_sha256=digest(raw),
                raw_bytes=len(raw),
                stored_sha256=digest(stored),
                stored_bytes=len(stored),
            )
        )

    for study, label in [('codec-study', 'codec'), ('knots-study', 'knot')]:
        folder = experiment / study
        report = json.loads((folder / 'report.json').read_text())
        if (
            report.get('status') != 'complete'
            or not report.get('source_unchanged')
            or not report.get('evidence_unchanged')
        ):
            raise ValueError('Need complete unchanged study: ' + study)
        copy(
            folder / 'report.json',
            label + '-study.json.gz',
            'Scored study: full rows, failures, configuration and source/input hashes',
        )
        copy(
            folder / 'protocol.json',
            label + '-protocol.json.gz',
            'Frozen premeasurement configuration',
        )
        copy(
            folder / 'measured-source.zip',
            label + '-measured-source.zip',
            'Measured first-party source snapshot',
            False,
        )
    for name in ('calibration-selection.json', 'selection-policy.json'):
        copy(
            experiment / 'codec-study' / name,
            'codec-' + name + '.gz',
            'Frozen before full-field evaluation',
        )
    copy(
        experiment / 'methods.json',
        'codec-methods-config.json.gz',
        'Exact ordered author-manifest configuration hashed by the initial protocol',
    )
    for name in (
        'codec-independent-validation.json',
        'verify_codec_witnesses.py',
        'final-tests.json',
        'final-tests.log',
    ):
        if (experiment / name).exists():
            copy(
                experiment / name,
                name + '.gz',
                'Independent witness verification or bounded final repository test evidence',
            )
    followup = experiment / 'mixpiece-runtime-study'
    if followup.exists():
        report = json.loads((followup / 'report.json').read_text())
        if (
            report.get('status') != 'complete'
            or not report.get('source_unchanged')
            or not report.get('evidence_unchanged')
        ):
            raise ValueError('Need complete unchanged runtime follow-up')
        copy(
            followup / 'report.json',
            'mixpiece-runtime-study.json.gz',
            'Separate runtime-only follow-up; initial results and selector replay remain unchanged',
        )
        copy(
            followup / 'protocol.json',
            'mixpiece-runtime-protocol.json.gz',
            'Frozen same numerical profiles/data/error bounds with one allocator environment change',
        )
        copy(
            followup / 'measured-source.zip',
            'mixpiece-runtime-measured-source.zip',
            'Runtime follow-up first-party source snapshot',
            False,
        )
        copy(
            experiment / 'mixpiece-runtime-plan.json',
            'mixpiece-runtime-plan.json.gz',
            'Plan frozen before the runtime-only follow-up',
        )
        copy(
            experiment / 'mixpiece-runtime-validation.json',
            'mixpiece-runtime-validation.json.gz',
            'All 24 archive witnesses and source snapshots verified; previously passing byte/error results preserved',
        )
        copy(
            experiment / 'authors/mixpiece/author_manifest_arena1.json',
            'authors/mixpiece/author_manifest_arena1.json.gz',
            'New launcher identity; identical author numerical/JAR dependencies',
        )
    supplement = experiment / 'bbsolver-validation-supplement'
    if supplement.exists():
        report = json.loads((supplement / 'report.json').read_text())
        original = (experiment / 'knots-study/report.json').read_bytes()
        if (
            report.get('status') != 'complete'
            or not report.get('source_unchanged')
            or report.get('original_study_sha256') != digest(original)
        ):
            raise ValueError('Need complete unchanged endpoint supplement bound to original report')
        copy(
            supplement / 'report.json',
            'validation-supplement.json.gz',
            'Acceptance-only endpoint-envelope correction; original rows are unchanged',
        )
        for name in (
            'protocol.json',
            'author_manifest.json',
            'replay-build-provenance.json',
            'endpoint-diagnostic.json',
            'independent-validation.json',
            'acceptance-only.patch',
        ):
            copy(
                supplement / name,
                'validation/' + name + '.gz',
                'Unchanged author numerical fit/evaluator with separately identified first-party validation correction',
            )
        copy(
            supplement / 'validation-source.zip',
            'validation/measured-source.zip',
            'Endpoint-validation first-party source snapshot',
            False,
        )
    coordination = experiment / 'knots-study/coordination-limits.json'
    if coordination.exists():
        copy(
            coordination,
            'coordination-limits.json.gz',
            'Stricter live coordinator memory limit before interleaving studies',
        )
    for author, names in AUTHOR_FILES.items():
        for name in names:
            scope = (
                'Pre-freeze infrastructure failure, excluded from scored codec trials'
                if 'initial-' in name
                else 'Pinned author build, validation and source/decoder identity'
            )
            copy(
                experiment / 'authors' / author / name,
                'authors/' + author + '/' + name + '.gz',
                scope,
            )
    copy(
        experiment / 'authors/synthetic-smoke.json',
        'authors/pfpl-sperr-synthetic-smoke.json.gz',
        'Pre-freeze native-file and fresh-decoder validation',
    )
    manifest = dict(
        schema=1,
        files=records,
        excluded='No third-party trajectory arrays, native compressed archives, downloaded author code, compiler products, JAR/JNI files or binaries are published here',
    )
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    (out / 'README.md').write_text('''# Round-two evidence

`codec-study.json.gz` contains the 15 calibration and up to 54 full-field evaluation trials; `knot-study.json.gz` contains the separately frozen allocation diagnostic. Failed and budget-exhausted attempts remain in their rows with no byte credit. The original, uncompressed reports are preserved in the external experiment directory. Use `gzip -dc FILE.json.gz` to inspect a published copy.

[`manifest.json`](manifest.json) records both the exact original-byte SHA256 and stored-file SHA256. Report-builder provenance hashes refer to the original report bytes. The two measured-source ZIPs contain first-party code used during measurement; they do not vendor author numerical implementations or trajectory arrays. Study reports retain the complete archive paths and SHA256 witnesses, while those archives remain outside Git.

The author folders preserve source/archive pins, build commands and limits, untouched-source checks, binary/decoder identities and small implementation-validation evidence. Mix-Piece's two `initial-*` logs are **pre-freeze infrastructure failures** (JVM mapping reservations and temporary JNI extraction), resolved under the same outer caps before measured calibration. They are separate from the scored trial failure count. PFPL's safe binary-I/O driver and Mix-Piece's exact-size Zstd metadata decode are transport adaptations; author numerical cores remain unchanged.

`coordination-limits.json.gz` records the knot coordinator's soft address-space reduction from 512 to 384 MiB before starting a second 384 MiB coordinator. The shared lock permits only one active worker/author pair. Together with the complementary 512/768 MiB active worker/child limits, this keeps the effective concurrent address-space allowances within 2 GiB. Individual-process RSS and CPU are unavailable for some killed/exceptional author trials; their enforced caps are not substituted for measurements.

When present, `mixpiece-runtime-study.json.gz` is a separate, predeclared repeat of all 6 calibration and 18 evaluation Mix-Piece trials with `MALLOC_ARENA_MAX=1`. Numerical settings, Java heap/reservations, author JARs and outer resource caps are unchanged. Its frozen plan/new launcher identity are included. It does not overwrite the initial study or its selector replay.

`validation-supplement.json.gz` preserves the later endpoint-envelope correction. One valid authored key range was initially rejected by our first-party I/O checks even though the author evaluator legally clamps the tails. The supplemental packet is freshly decoded/audited under the same numerical settings. Its original-study hash, narrow patch, new first-party replay identity and source snapshot are retained separately; initial outcomes and costs remain unchanged.

See [protocol](../../../../cookbook/report.md#evidence), [reproduction](../../../../cookbook/report.md#evidence) and the [measured report](../../../../cookbook/report.md#evidence).
''')
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    result = publish(a.experiment.resolve(strict=True), a.output_dir.resolve())
    print(
        json.dumps(
            dict(
                files=len(result['files']),
                stored_bytes=sum(x['stored_bytes'] for x in result['files']),
            )
        )
    )


if __name__ == '__main__':
    main()

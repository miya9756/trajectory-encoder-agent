"""Verify archived benchmark identities and strict run/error/resource contracts.

This checks stored evidence, not geometry against unavailable source datasets.
To re-audit original coordinates, prepare those datasets and rerun the benchmark.
"""

from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(directory, extract=None):
    directory = Path(directory)
    manifest = json.loads((directory / 'evidence-manifest.json').read_text())
    reports = {}
    for item in manifest['files']:
        relative = Path(item['file'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe evidence path')
        payload = (directory / relative).read_bytes()
        if len(payload) != item['bytes'] or sha(payload) != item['sha256']:
            raise ValueError('Evidence identity mismatch: ' + str(relative))
        if relative.suffix == '.gz':
            with gzip.open(directory / relative, 'rb') as stream:
                decoded = stream.read((64 << 20) + 1)
            if len(decoded) > 64 << 20 or sha(decoded) != item['uncompressed_sha256']:
                raise ValueError('Decompressed evidence identity/size mismatch')
            if extract:
                target = Path(extract) / relative.name.removesuffix('.gz')
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(decoded)
            if item.get('formal_run'):
                reports[relative.name.removesuffix('.json.gz')] = json.loads(decoded)
    measurements = 0
    for name, report in reports.items():
        if (
            not report['complete_requested_run']
            or not report['full_frozen_split']
            or report['failed_measurements']
            or report.get('code_changed_during_run')
            or report.get('bounded_stop_reason')
        ):
            raise ValueError('Incomplete or changing formal run: ' + name)
        policy = report['resource_controls']
        if (
            not policy['address_space_hard_limit_enabled']
            or policy['memory_budget_bytes'] != 2**31
            or not 1 <= policy['threads'] <= 8
            or policy['blas_threads'] != 1
        ):
            raise ValueError('Resource policy differs: ' + name)
        for row in report['rows']:
            if (
                row['status'] != 'passed'
                or not row['passed']
                or not row['mask_exact']
                or not row['times_exact']
                or row['max_error'] > row['epsilon']
            ):
                raise ValueError('Failed stored decode audit')
        measurements += len(report['rows'])
    if (
        not {'calibration', 'heldout', 'synthetic', 'million-1', 'million-8', 'heldout-repeat'}
        <= reports.keys()
    ):
        raise ValueError('Missing a formal report')
    one, eight = reports['million-1'], reports['million-8']
    if not one['full_million_tracks'] or not eight['full_million_tracks']:
        raise ValueError('Incomplete million-track stream')

    def indexed(report):
        return {(r['case'], r['method'], r['epsilon']): r for r in report['rows']}

    a, b = indexed(one), indexed(eight)
    if a.keys() != b.keys():
        raise ValueError('Parallel source coverage differs')
    for key, r in a.items():
        s = b[key]
        for field in ('source_sha256', 'encoded_sha256', 'encoded_bytes', 'max_error', 'rms_error'):
            if r[field] != s[field]:
                raise ValueError('Parallel identity differs: ' + field)
    return dict(
        files_verified=len(manifest['files']),
        formal_runs=len(reports),
        stored_decode_audits_verified=measurements,
        parallel_packet_pairs_verified=len(a),
        source_geometry_reaudited=False,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--extract', type=Path)
    args = p.parse_args(argv)
    print(json.dumps(verify(args.directory, args.extract), indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

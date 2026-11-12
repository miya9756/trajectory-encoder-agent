"""Export frozen GrowFields demo metadata for a cross-dataset evidence table.

This module uses only the standard library. It opens no source arrays or
trajectory packets and never runs a codec. Its timing labels deliberately
retain the exploratory demo's narrower measurement boundary.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path


REPORT = 'trajectory_agent/web/growfields/report.json'
PROFILES = (
    'lossless',
    'delta',
    'delta2',
    'temporal',
    'grouped-motion',
    'grouped-plas',
    'affine',
    'rigid',
)
TIMING_SCOPE = (
    'One exploratory pass of this candidate only, summed across 128-track '
    'batches. Encode uses verify=False and excludes native decode, source audit, '
    'browser export and other candidates. Native decode is immediate in the '
    'same process with source arrays resident. No repeated-run/isolated '
    'decoder or whole-selector latency measurement; first-use compilation may occur.'
)


def _require(condition, message):
    if not condition:
        raise ValueError('GrowFields evidence: ' + message)


def _number(value, name):
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0, 'invalid ' + name)
    return value


def _source(root, relative):
    path = root / relative
    _require(path.is_file() and not path.is_symlink(), 'missing/unsafe ' + relative)
    _require(path.resolve().is_relative_to(root), 'source escapes root')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return dict(path=relative, sha256=digest.hexdigest())


def extract(root: Path) -> dict:
    """Read the single saved bake study; do not promote it to a SOTA benchmark."""
    root = Path(root).resolve(strict=True)
    path = root / REPORT
    _require(
        path.is_file() and path.stat().st_size <= 8 << 20, 'missing or oversized frozen report'
    )
    report = json.loads(path.read_text())
    _require(
        report.get('schema') == 1 and report.get('status') == 'complete', 'study is not complete'
    )
    _require(
        report.get('source_code_unchanged') is True
        and report['source_code_sha256'] == report['source_code_end_sha256'],
        'source changed during the original study',
    )
    shape = report['data_shape']
    _require(
        len(shape) == 3
        and all(type(v) is int and v > 0 for v in shape)
        and shape[2] == 3
        and report['source_dtype'] == 'float32',
        'unexpected XYZ/source dtype',
    )
    tracks, frames, _ = shape
    visible = report['visible_positions']
    total = tracks * frames
    _require(
        type(visible) is int and 0 < visible <= total and report['total_positions'] == total,
        'visible coverage differs',
    )
    raw = report['raw']
    expected_raw = dict(
        dense_coordinate_bytes=total * 12,
        visibility_bytes=total,
        timestamp_bytes=frames * 8,
        static_organ_bytes=tracks * 4,
    )
    for name, value in expected_raw.items():
        _require(raw[name] == value, 'raw byte accounting differs: ' + name)
    dense_bytes = sum(expected_raw.values())
    visible_bytes = visible * 12 + total + frames * 8 + tracks * 4
    _require(
        raw['total_bytes'] == dense_bytes
        and raw['visible_only_packed_total_bytes'] == visible_bytes,
        'complete raw denominators differ',
    )
    candidates = report['candidates']
    _require(
        len(candidates) == 8
        and tuple(c['label'] for c in candidates) == PROFILES
        and tuple(c['label'] for c in report['profiles']) == PROFILES,
        'finite eight-candidate plan differs',
    )
    epsilon = _number(report['metrics']['epsilon'], 'epsilon')
    _require(epsilon > 0, 'nonpositive epsilon')
    controls = report['resource_controls']
    _require(
        controls['threads'] == controls['blas_threads'] == 1 and controls['batch_tracks'] == 128,
        'original batch/thread scope differs',
    )
    expected_packets = (tracks + 127) // 128
    rows = []
    for index, candidate in enumerate(candidates):
        _require(
            candidate.get('passed') is True
            and candidate.get('full_coverage') is True
            and candidate['visible_positions'] == visible
            and candidate['packets'] == expected_packets,
            'candidate lacks complete passing coverage: ' + candidate['label'],
        )
        size = candidate['native_with_static_labels_bytes']
        browser = candidate['browser_bytes']
        _require(
            type(size) is int
            and size > 0
            and size == candidate['native_archive_bytes'] + tracks * 4,
            'native archive/organ byte accounting differs',
        )
        _require(
            browser is None or type(browser) is int and browser > 0, 'invalid browser bundle size'
        )
        maximum = _number(candidate['max_error'], 'maximum error')
        rms = _number(candidate['rms_error'], 'RMS error')
        _require(rms <= maximum <= epsilon, 'candidate exceeds the source error bound')
        _require(
            math.isclose(
                candidate['squared_error_sum'], rms * rms * visible, rel_tol=1e-12, abs_tol=1e-12
            ),
            'RMS accounting differs',
        )
        rows.append(
            dict(
                method_id=candidate['label'],
                label=candidate['label'],
                codec_method=candidate['method'],
                options=candidate['options'],
                role='shipped_browser_demo'
                if candidate['label'] == report['browser_selected_label']
                else 'component',
                cohort='G-demo',
                native_bytes=size,
                browser_bytes=browser,
                native_archive_bytes=candidate['native_archive_bytes'],
                static_organ_bytes=tracks * 4,
                encode_seconds=_number(candidate['encode_seconds'], 'candidate encode time'),
                decode_seconds=_number(
                    candidate['decode_seconds'], 'same-process native decode time'
                ),
                audit_seconds=_number(candidate['audit_seconds'], 'source audit time'),
                browser_export_seconds=_number(
                    candidate['browser_export_seconds'], 'browser export time'
                )
                if browser is not None
                else None,
                browser_decode_seconds=None,
                verified_encode_seconds=None,
                selection_seconds=None,
                max_error=maximum,
                rms_error=rms,
                epsilon=epsilon,
                full_coverage=True,
                native_raw_ratio=dense_bytes / size,
                browser_raw_ratio=dense_bytes / browser if browser is not None else None,
                timing_scope=TIMING_SCOPE,
                source=dict(path=REPORT, pointer=f'/candidates/{index}'),
            )
        )
    by_label = {row['method_id']: row for row in rows}
    browser_rows = [row for row in rows if row['browser_bytes'] is not None]
    _require(len(browser_rows) == 6, 'browser-compatible candidate count differs')
    browser_best = min(browser_rows, key=lambda row: row['browser_bytes'])
    native_best = min(rows, key=lambda row: row['native_bytes'])
    _require(
        browser_best['method_id'] == report['browser_selected_label'] == 'grouped-motion'
        and native_best['method_id'] == report['native_best_label'] == 'temporal',
        'declared winner differs from the finite measured objective',
    )
    metrics = report['metrics']
    _require(
        metrics['browser_bytes'] == browser_best['browser_bytes']
        and metrics['native_bytes'] == browser_best['native_bytes']
        and metrics['all_family_best_native_bytes'] == native_best['native_bytes']
        and metrics['full_coverage'] is True
        and metrics['audit_passed'] is True,
        'selected bundle metrics disagree',
    )
    audit = report['browser_audit']
    _require(
        audit['passed'] is True
        and audit['visible_samples'] == visible
        and audit['all_tracks_and_sample_times_preserved'] is True
        and audit['original_organ_labels_preserved'] is True
        and audit['browser_bytes'] == browser_best['browser_bytes'],
        'browser replay lacks full identity/source acceptance',
    )
    return dict(
        schema=1,
        sources=[
            _source(root, relative)
            for relative in (REPORT, 'benchmarks/growfields_bake.py', 'docs/cookbook/report.md')
        ],
        dataset=dict(
            dataset_id='growfields',
            label='GrowFields local baked-plant demo',
            cohort='G-demo',
            sequence_name=report['sequence_name'],
            fields=1,
            shape=shape,
            tracks=tracks,
            frames=frames,
            visible_positions=visible,
            total_positions=total,
            raw_dense_bytes=dense_bytes,
            raw_visible_bytes=visible_bytes,
            epsilon=epsilon,
            coordinate_unit=report['coordinate_unit'],
            time_unit=report['time_unit'],
            source_dtype=report['source_dtype'],
            full_coverage=True,
            input_visibility='births/gaps; original mask retained'
            if visible < total
            else 'complete',
            fully_observed=visible == total,
            fixed_mesh_topology=False,
            organ_count=len(report['provenance']['births']),
            input_sha256={name: item['sha256'] for name, item in report['source_files'].items()},
            resource_controls=controls,
            study_elapsed_seconds=_number(
                report['elapsed_seconds'], 'whole exploratory study elapsed time'
            ),
            process_peak_rss_bytes=report['process_peak_rss_bytes'],
            training_scope=report['training_status'],
            error_reference='Local model bake; neural fitting error against plant scans is separate',
            comparison_status='Demo-only first-party comparison; no matched academic SOTA benchmark',
            academic_baselines_tested=[],
            current_mesh_selector_tested=False,
            generic_streaming_pilot_selector_tested=False,
        ),
        rows=rows,
        selection=dict(
            browser_objective='Smallest passing complete browser-compatible bundle among six candidates',
            browser_winner=browser_best['method_id'],
            browser_bytes=browser_best['browser_bytes'],
            browser_dense_ratio=dense_bytes / browser_best['browser_bytes'],
            browser_delta_bytes=by_label['delta']['browser_bytes'],
            browser_delta_saving_percent=100
            * (1 - browser_best['browser_bytes'] / by_label['delta']['browser_bytes']),
            native_objective='Smallest passing complete native archive plus organ-label sidecar among eight candidates',
            native_winner=native_best['method_id'],
            native_bytes=native_best['native_bytes'],
            native_dense_ratio=dense_bytes / native_best['native_bytes'],
            objective_note='Browser and native objectives have different winners; no global compression optimum or current generic-selector evaluation',
        ),
        timing_scope=dict(
            description=TIMING_SCOPE,
            repetitions=1,
            encode_is_verified_api_timing=False,
            encode_includes_selection=False,
            native_decode_isolated=False,
            source_resident_during_native_decode=True,
            browser_decode_seconds=None,
            browser_replay_and_audit_seconds=_number(
                audit['seconds'], 'browser replay/audit elapsed time'
            ),
            browser_replay_note='Includes Node startup, JS decoding, file I/O, identity checks and source audit; not isolated decoder latency',
        ),
    )

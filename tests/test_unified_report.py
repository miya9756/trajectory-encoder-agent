"""Audit reporting boundaries without numerical runtimes or author binaries."""

from __future__ import annotations

import copy
import gzip
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import shutil
import unittest
import zipfile

PATH = Path(__file__).resolve().parents[1] / 'scripts/build_unified_report.py'
SPEC = importlib.util.spec_from_file_location('build_unified_report', PATH)
reporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporter)


def fixture():
    samples = [
        dict(
            id='a',
            split='evaluation',
            initial_bbox_diagonal=2.0,
            raw_geometry_bytes=1000,
            shape=[2, 1, 3],
        ),
        dict(
            id='b',
            split='evaluation',
            initial_bbox_diagonal=4.0,
            raw_geometry_bytes=2000,
            shape=[4, 2, 3],
        ),
    ]
    protocol = dict(samples=samples, methods={'mdz': {}, 'pfpl': {}}, ratios=[0.0005], repeats=3)
    protocol['planned_cases'] = [
        dict(method=m, sample_id=s['id'], epsilon_ratio=0.0005)
        for m in protocol['methods']
        for s in samples
    ]
    rows = []
    for method in protocol['methods']:
        for index, sample in enumerate(samples):
            size = 100 * (index + 1)
            audit = dict(
                audit_passed=True,
                full_coverage=True,
                visible_samples=2 + index * 6,
                exact_original_timestamps=True,
                exact_original_identities=True,
                rms_error=0.0001 * (index + 1),
                max_error=0.0002 * (index + 1),
            )
            values = [1.0, 100.0, 2.0] if index == 0 else [10.0, 11.0, 100.0]
            rows.append(
                dict(
                    method=method,
                    sample_id=sample['id'],
                    epsilon_ratio=0.0005,
                    epsilon=0.0005 * sample['initial_bbox_diagonal'],
                    status='pass',
                    complete_bytes=size,
                    archive_sha256='a' * 64,
                    independent_audit=audit,
                    warmup_decoded_sha256='c' * 64,
                    source_loaded_after_all_decode_timers=True,
                    encode_repetitions=[
                        dict(
                            verified_encode_seconds=x,
                            complete_bytes=size,
                            archive_sha256='a' * 64,
                            audit=copy.deepcopy(audit),
                        )
                        for x in values
                    ],
                    decode_repetitions=[
                        dict(decode_seconds=x / 10, decoded_sha256='c' * 64) for x in values
                    ],
                    encode_process=dict(cpu_seconds=1, max_individual_process_rss_mib=100 + index),
                    decode_process=dict(cpu_seconds=2, max_individual_process_rss_mib=90 + index),
                )
            )
    return dict(
        status='complete',
        protocol=protocol,
        protocol_sha256=reporter.identity(protocol),
        rows=rows,
        source_unchanged=True,
        evidence_unchanged=True,
        expected_cases=4,
        finished_cases=4,
        failed_cases=0,
        all_cases_passed=True,
    )


def write_fixture_study(folder):
    report = fixture()
    protocol = report['protocol']
    source = b'# frozen measured source\n'
    archive = folder / 'measured-source.zip'
    with zipfile.ZipFile(archive, 'w') as writer:
        writer.writestr('runtime.py', source)
    protocol['source_sha256'] = {'runtime.py': reporter.hashlib.sha256(source).hexdigest()}
    protocol['measured_source_zip_sha256'] = reporter.digest(archive)
    previous = folder / 'previous-selection.json'
    previous.write_text('{}\n')
    configuration = folder / 'methods.json'
    configuration.write_text(
        json.dumps(
            dict(authors={}, calibration_evidence_sha256={str(previous): reporter.digest(previous)})
        )
    )
    protocol['methods_config_sha256'] = reporter.digest(configuration)
    protocol['evidence_sha256'] = {
        str(configuration): reporter.digest(configuration),
        str(previous): reporter.digest(previous),
    }
    for index, row in enumerate(report['rows']):
        sample = next(s for s in protocol['samples'] if s['id'] == row['sample_id'])
        for phase in ('encode', 'decode'):
            name = f'{index:03d}-{phase}'
            directory = folder / 'trials' / name
            directory.mkdir(parents=True)
            row[phase + '_process'].update(trial_id=name, status='pass', process_returncode=0)
            request = dict(
                phase=phase,
                method=row['method'],
                epsilon_ratio=row['epsilon_ratio'],
                epsilon=row['epsilon'],
                sample=sample,
                definition=protocol['methods'][row['method']],
                source_sha256=protocol['source_sha256'],
                evidence_sha256=protocol['evidence_sha256'],
            )
            result = dict(
                status='pass',
                archive_sha256=row['archive_sha256'],
                complete_bytes=row['complete_bytes'],
                **{phase + '_repetitions': row[phase + '_repetitions']},
            )
            if phase == 'decode':
                result.update(
                    independent_audit=row['independent_audit'],
                    source_loaded_after_all_decode_timers=True,
                    warmup_decoded_sha256='c' * 64,
                    phase='post-timing-source-audit',
                )
            supervised = dict(result, **row[phase + '_process'])
            for filename, value in (
                ('request.json', request),
                ('result.json', result),
                ('row.json', supervised),
            ):
                (directory / filename).write_text(json.dumps(value))
            (directory / 'process.log').write_text('normal exit\n')
            if phase == 'encode':
                (directory / 'warmup-process.log').write_text('warmup normal exit\n')
                (directory / 'archive.bin').write_bytes(b'not embedded in evidence')
    report['protocol_sha256'] = reporter.identity(protocol)
    (folder / 'protocol.json').write_text(json.dumps(protocol))
    (folder / 'report.json').write_text(json.dumps(report))
    return report


class UnifiedReport(unittest.TestCase):
    def test_time_pooling_and_original_sample_weighting(self):
        result = reporter.aggregate(fixture())[0]
        self.assertEqual(result['verified_encode_seconds']['median'], 13.0)
        self.assertEqual(result['verified_encode_seconds']['minimum'], 11.0)
        self.assertEqual(result['verified_encode_seconds']['maximum'], 200.0)
        self.assertEqual(
            result['verified_encode_seconds']['per_index_pooled_seconds'], [11.0, 111.0, 102.0]
        )
        self.assertEqual(result['complete_bytes'], 300)
        self.assertEqual(result['raw_bytes'], 3000)
        self.assertEqual(result['visible_samples'], 10)
        self.assertAlmostEqual(result['rms_percent_D0'], 0.005)
        self.assertEqual(result['max_individual_process_rss_mib'], 101)
        self.assertEqual(result['total_trial_cpu_seconds'], 6)

    def test_failed_decode_cannot_create_partial_winning_size_or_latency(self):
        report = fixture()
        row = report['rows'][1]
        row.update(status='failed', complete_bytes=None, decode_process=None, decode_repetitions=[])
        report.update(failed_cases=1, all_cases_passed=False)
        result = reporter.aggregate(report)[0]
        self.assertIsNone(result['complete_bytes'])
        self.assertIsNone(result['verified_encode_seconds'])
        self.assertIsNone(result['decode_seconds'])
        self.assertIsNone(result['rms_percent_D0'])
        self.assertIsNone(result['total_trial_cpu_seconds'])
        self.assertIsNone(result['max_individual_process_rss_mib'])
        self.assertEqual(result['passing_clips'], 1)
        self.assertEqual(result['known_max_individual_process_rss_mib'], 101)

    def test_missing_clip_cannot_become_a_completed_study(self):
        report = fixture()
        report['rows'].pop(1)
        with self.assertRaisesRegex(ValueError, 'Completed case counts'):
            reporter.aggregate(report)

    def test_duplicate_or_out_of_scope_rows_are_rejected(self):
        report = fixture()
        report['rows'].append(copy.deepcopy(report['rows'][0]))
        report['finished_cases'] += 1
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            reporter.aggregate(report)
        report = fixture()
        report['rows'][0]['epsilon'] *= 2
        with self.assertRaisesRegex(ValueError, 'absolute tolerance'):
            reporter.aggregate(report)

    def test_passed_row_must_keep_source_audits_and_first_packet(self):
        report = fixture()
        report['rows'][0]['independent_audit']['max_error'] = 1
        with self.assertRaisesRegex(ValueError, 'source-audited'):
            reporter.aggregate(report)
        report = fixture()
        report['rows'][0]['encode_repetitions'][0]['complete_bytes'] -= 1
        with self.assertRaisesRegex(ValueError, 'first encoding repetition'):
            reporter.aggregate(report)

    def test_valid_nondeterministic_packets_do_not_get_rejected(self):
        report = fixture()
        report['rows'][0]['encode_repetitions'][1].update(
            complete_bytes=99, archive_sha256='b' * 64
        )
        result = reporter.aggregate(report)[0]
        self.assertEqual(result['complete_bytes'], 300)
        self.assertEqual(result['repeated_complete_bytes_range'], dict(minimum=299, maximum=300))
        self.assertEqual(result['variable_packet_hash_clips'], 1)
        self.assertEqual(result['variable_packet_size_clips'], 1)

    def test_decode_source_before_timing_cannot_pass(self):
        report = fixture()
        report['rows'][0]['source_loaded_after_all_decode_timers'] = False
        with self.assertRaisesRegex(ValueError, 'source-free timing'):
            reporter.aggregate(report)

    def test_every_repeat_needs_exact_clock_identity_and_full_count(self):
        report = fixture()
        report['rows'][0]['encode_repetitions'][1]['audit']['visible_samples'] -= 1
        with self.assertRaisesRegex(ValueError, 'original-source audit'):
            reporter.aggregate(report)
        report = fixture()
        report['rows'][0]['independent_audit']['exact_original_timestamps'] = False
        with self.assertRaisesRegex(ValueError, 'source-audited storage'):
            reporter.aggregate(report)

    def test_decoder_repeated_and_warmup_digests_are_checked(self):
        report = fixture()
        report['rows'][0]['decode_repetitions'][0]['decoded_sha256'] = 'd' * 64
        with self.assertRaisesRegex(ValueError, 'decoder digests'):
            reporter.aggregate(report)
        report = fixture()
        report['rows'][0]['warmup_decoded_sha256'] = 'invalid'
        with self.assertRaisesRegex(ValueError, 'decoder digests'):
            reporter.aggregate(report)

    def test_protocol_identity_plan_and_counts_are_checked(self):
        report = fixture()
        report['protocol']['repeats'] = 2
        with self.assertRaisesRegex(ValueError, 'protocol identity'):
            reporter.aggregate(report)
        report = fixture()
        report['protocol']['planned_cases'].pop()
        report['protocol_sha256'] = reporter.identity(report['protocol'])
        with self.assertRaisesRegex(ValueError, 'complete finite catalogue'):
            reporter.aggregate(report)

    def test_raw_phase_certificates_and_all_phase_metadata_are_preserved(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            write_fixture_study(folder)
            result = reporter.load_study(folder)
            self.assertEqual(len(reporter.summarize(result)['decoder_certificates']), 4)
            output = folder / 'rendered'
            evidence = reporter.archive_evidence(folder, output, result)
            self.assertLess(evidence['aggregate_metadata_input_bytes'], reporter.MAX_METADATA_BYTES)
            with zipfile.ZipFile(output / 'evidence' / 'phase-records.zip') as archive:
                self.assertIn('trials/000-encode/request.json', archive.namelist())
                self.assertIn('trials/000-encode/warmup-process.log', archive.namelist())
                self.assertIn('trials/000-decode/result.json', archive.namelist())
                self.assertFalse(any(name.endswith('archive.bin') for name in archive.namelist()))
            with zipfile.ZipFile(output / 'evidence' / 'configuration.zip') as archive:
                self.assertIn('methods.json', archive.namelist())
                self.assertTrue(any(name.startswith('calibration/') for name in archive.namelist()))

    def test_changed_raw_warmup_digest_cannot_certify_merged_timings(self):
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            write_fixture_study(folder)
            path = folder / 'trials' / '000-decode' / 'result.json'
            value = json.loads(path.read_text())
            value['warmup_decoded_sha256'] = 'd' * 64
            path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'decoder digests'):
                reporter.load_study(folder)

    def test_separate_segments_remain_portable_without_original_paths(self):
        with tempfile.TemporaryDirectory() as raw:
            base = Path(raw)
            original = base / 'original'
            original.mkdir()
            complete = write_fixture_study(original)
            continued = base / 'continued'
            (continued / 'trials').mkdir(parents=True)
            combined = base / 'combined'
            combined.mkdir()
            all_rows = copy.deepcopy(complete['rows'])
            for index, row in enumerate(all_rows):
                segment = original if index < 2 else continued
                row['phase_paths'] = {}
                for phase in ('encode', 'decode'):
                    name = row[phase + '_process']['trial_id']
                    if index >= 2:
                        shutil.move(original / 'trials' / name, continued / 'trials' / name)
                    row['phase_paths'][phase] = str(segment / 'trials' / name)
            first = copy.deepcopy(complete)
            first.update(
                status='incomplete', rows=all_rows[:2], finished_cases=2, all_cases_passed=False
            )
            (original / 'report.json').write_text(json.dumps(first))
            second = copy.deepcopy(complete)
            second['protocol']['planned_cases'] = second['protocol']['planned_cases'][2:]
            second.update(
                rows=all_rows[2:],
                expected_cases=2,
                finished_cases=2,
                protocol_sha256=reporter.identity(second['protocol']),
            )
            (continued / 'protocol.json').write_text(json.dumps(second['protocol']))
            (continued / 'report.json').write_text(json.dumps(second))
            segments = [
                dict(
                    id=name,
                    study_dir=str(folder),
                    report_sha256=reporter.digest(folder / 'report.json'),
                    protocol_sha256=r['protocol_sha256'],
                    elapsed_seconds=1,
                    measured_source_zip_sha256=complete['protocol']['measured_source_zip_sha256'],
                )
                for name, folder, r in (
                    ('original', original, first),
                    ('continued', continued, second),
                )
            ]
            complete.update(
                rows=all_rows, execution_segments=segments, summed_segment_elapsed_seconds=2
            )
            (combined / 'report.json').write_text(json.dumps(complete))
            for name in ('protocol.json', 'methods.json', 'measured-source.zip'):
                shutil.copyfile(original / name, combined / name)
            result = reporter.load_study(combined)
            output = base / 'output'
            reporter.archive_evidence(combined, output, result)
            portable = base / 'portable'
            portable.mkdir()
            for name in ('report.json', 'protocol.json'):
                (portable / name).write_bytes(
                    gzip.decompress((output / 'evidence' / (name + '.gz')).read_bytes())
                )
            for name in ('phase-records.zip', 'configuration.zip'):
                with zipfile.ZipFile(output / 'evidence' / name) as archive:
                    archive.extractall(portable)
            shutil.copyfile(
                output / 'evidence' / 'measured-source.zip', portable / 'measured-source.zip'
            )
            shutil.rmtree(original)
            shutil.rmtree(continued)
            shutil.rmtree(combined)
            rebuilt = reporter.load_study(portable)
            self.assertEqual(len(rebuilt['rows']), 4)
            self.assertEqual(rebuilt['execution_segments'], segments)

    def test_descriptive_frontier_includes_lossless_point(self):
        points = [
            dict(method='lossless', size=100, error=0),
            dict(method='lossy', size=80, error=0.1),
            dict(method='worse', size=110, error=0.2),
        ]
        self.assertEqual(reporter.frontier(points, ('size', 'error')), ['lossless', 'lossy'])

    def test_twelve_method_discovery_projection_is_bounded_and_omits_repetitions(self):
        report = fixture()
        seeds = copy.deepcopy(report['rows'][:2])
        methods = [m for m in reporter.LABELS if m != 'portfolio']
        ratios = [0.0001, 0.0005, 0.001]
        rows = []
        for method in methods:
            for ratio in ratios:
                for seed in seeds:
                    row = copy.deepcopy(seed)
                    row.update(
                        method=method,
                        epsilon_ratio=ratio,
                        epsilon=next(
                            s['initial_bbox_diagonal']
                            for s in report['protocol']['samples']
                            if s['id'] == row['sample_id']
                        )
                        * ratio,
                    )
                    rows.append(row)
        report['protocol'].update(
            methods={m: {} for m in methods},
            ratios=ratios,
            planned_cases=[
                {k: row[k] for k in ('method', 'sample_id', 'epsilon_ratio')} for row in rows
            ],
        )
        report.update(
            rows=rows,
            expected_cases=len(rows),
            finished_cases=len(rows),
            protocol_sha256=reporter.identity(report['protocol']),
        )
        raw = reporter.compact_json(reporter.summarize(report))
        value = json.loads(raw)
        self.assertLessEqual(len(raw.encode()), 12 << 10)
        self.assertEqual(len(value['middle_bound']), 12)
        self.assertEqual(
            set(value['middle_bound'][0]),
            {
                'method',
                'complete_bytes',
                'rms_percent_D0',
                'max_over_epsilon',
                'encode_seconds',
                'decode_seconds',
                'passed',
                'failed',
            },
        )
        self.assertEqual(set(value['middle_bound'][0]['encode_seconds']), {'median', 'min', 'max'})
        self.assertNotIn('per_index_pooled_seconds', raw)
        self.assertNotIn('max_individual_process_rss_mib', raw)

    def test_model_breakdown_pools_all_first_packets_and_checks_remainder(self):
        report = fixture()
        report['protocol']['methods'] = {'mdz': {}, 'mdz-combined': {}}
        for row in report['rows']:
            if row['method'] == 'pfpl':
                row['method'] = 'mdz-combined'
                row['metrics'] = dict(
                    inner_metrics=dict(
                        model_bytes=row['complete_bytes'] // 10,
                        author_stream_bytes=row['complete_bytes'] // 2,
                    )
                )
        report['protocol']['planned_cases'] = [
            {k: row[k] for k in ('method', 'sample_id', 'epsilon_ratio')} for row in report['rows']
        ]
        report['protocol_sha256'] = reporter.identity(report['protocol'])
        value = reporter.combined_storage_breakdown(report)[0]
        self.assertTrue(value['available'])
        self.assertEqual(value['complete_bytes'], 300)
        self.assertEqual(value['model_bytes'], 30)
        self.assertEqual(value['author_correction_stream_bytes'], 150)
        self.assertEqual(value['remainder_bytes'], 120)
        self.assertEqual(value['component_percent']['model_bytes'], 10.0)
        self.assertEqual(len(value['cases']), 2)
        report['rows'][2]['metrics']['inner_metrics']['model_bytes'] = 90
        with self.assertRaisesRegex(ValueError, 'byte decomposition'):
            reporter.combined_storage_breakdown(report)


if __name__ == '__main__':
    unittest.main()

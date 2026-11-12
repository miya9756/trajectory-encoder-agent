"""Metadata-only report scope, portable provenance and frame-witness checks."""

import copy
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import unified

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'dt4d_report_test', ROOT / 'scripts/build_dt4d_report.py'
)
reporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporter)


def fixture():
    methods = unified.definitions()
    samples = []
    for i in range(6):
        samples.append(
            dict(
                id=str(i),
                split='evaluation',
                shape=[3, 60, 3],
                faces=1,
                initial_bbox_diagonal=2.0,
                raw_geometry_bytes=2652,
            )
        )
    plan = dict(
        methods=methods,
        ratios=[0.0001, 0.0005, 0.001],
        repeats=3,
        limits=unified.LIMITS,
        recipe={'sort': 'fixed'},
        selected=[
            dict(id=s['id'], source_bytes=100, frames=60, vertices=3, triangles=1) for s in samples
        ],
        dataset={'name': 'DeformingThings4D'},
        author_config={'sha256': 'b' * 64},
    )
    manifest = dict(
        samples=samples, frozen_plan_sha256='d' * 64, preparation_source_sha256='e' * 64
    )
    p = dict(
        samples=samples,
        methods=methods,
        ratios=plan['ratios'],
        repeats=3,
        limits=unified.LIMITS,
        frozen_input_plan_sha256='d' * 64,
        pre_geometry_selection=plan['recipe'],
        source_preparation_code_sha256='e' * 64,
        authors={'mdz': {'binary': 'pinned'}},
        data_manifest_sha256='a' * 64,
        methods_config_sha256='b' * 64,
        source_sha256={},
        hardware={},
        diagnostic_subset=False,
        scope='Fresh DT4D synthetic metadata fixture; every original frame',
    )
    rows = []
    for method in methods:
        for sample in samples:
            for ratio in plan['ratios']:
                audit = dict(
                    audit_passed=True,
                    full_coverage=True,
                    visible_samples=180,
                    exact_original_timestamps=True,
                    exact_original_identities=True,
                    rms_error=ratio / 5,
                    max_error=ratio,
                )
                rows.append(
                    dict(
                        method=method,
                        sample_id=sample['id'],
                        epsilon_ratio=ratio,
                        epsilon=ratio * 2,
                        status='pass',
                        complete_bytes=100,
                        archive_sha256='a' * 64,
                        warmup_decoded_sha256='c' * 64,
                        source_loaded_after_all_decode_timers=True,
                        independent_audit=audit,
                        encode_repetitions=[
                            dict(
                                verified_encode_seconds=t,
                                complete_bytes=100,
                                archive_sha256='a' * 64,
                                audit=copy.deepcopy(audit),
                            )
                            for t in (1.0, 0.9, 1.1)
                        ],
                        decode_repetitions=[
                            dict(decode_seconds=t, decoded_sha256='c' * 64)
                            for t in (0.1, 0.09, 0.11)
                        ],
                    )
                )
    p['planned_cases'] = [{k: r[k] for k in ('method', 'sample_id', 'epsilon_ratio')} for r in rows]
    report = dict(
        status='complete',
        source_unchanged=True,
        evidence_unchanged=True,
        all_cases_passed=True,
        expected_cases=216,
        finished_cases=216,
        failed_cases=0,
        rows=rows,
        protocol=p,
        protocol_sha256=reporter.U.identity(p),
    )
    return report, manifest, plan


def frame_fixture(root):
    queries = [
        dict(
            frame=i,
            untimed_warmup_seconds=0.01,
            expected_full_decode_frame_sha256='f' * 64,
            repetitions=[dict(frame_seconds=0.01, frame_sha256='f' * 64) for _ in range(3)],
        )
        for i in (0, 15, 30, 45, 59)
    ]
    extra = dict(seconds=0.2, decoded_sha256='c' * 64)
    row = dict(
        status='pass',
        sample_id='a',
        warmup_decoded_sha256='c' * 64,
        frame_queries=queries,
        extra_audit_decode=extra,
        decode_process={'trial_id': '000-decode'},
    )
    report = dict(
        rows=[row],
        protocol=dict(
            samples=[dict(id='a', shape=[3, 60, 3])],
            repeats=3,
            frame_queries={'a': [0, 15, 30, 45, 59]},
        ),
    )
    folder = root / 'trials/000-decode'
    folder.mkdir(parents=True)
    for name in ('result.json', 'row.json'):
        (folder / name).write_text(
            json.dumps(dict(frame_queries=queries, extra_audit_decode=extra))
        )
    return report, folder


class FreshReport(unittest.TestCase):
    def test_complete_primary_must_match_pre_geometry_freeze(self):
        report, manifest, plan = fixture()
        reporter.validate_primary(report, manifest, plan)
        changed = copy.deepcopy(manifest)
        changed['preparation_source_sha256'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'pre-geometry'):
            reporter.validate_primary(report, changed, plan)
        report['rows'].pop()
        with self.assertRaises(ValueError):
            reporter.validate_primary(report, manifest, plan)

    def test_nested_legacy_summary_uses_fresh_protocol_scope_and_actual_frame_counts(self):
        primary, manifest, plan = fixture()
        sequence = copy.deepcopy(primary)
        names = {'mdz': 'sequence-whole', 'hrtc': 'sequence-b64'}
        sequence['rows'] = [r for r in sequence['rows'] if r['method'] in names]
        for row in sequence['rows']:
            row['method'] = names[row['method']]
            row['frame_queries'] = [
                dict(repetitions=[{'frame_seconds': 0.01} for _ in range(3)]) for _ in range(5)
            ]
        p = sequence['protocol']
        p['methods'] = {name: {} for name in names.values()}
        p['planned_cases'] = [
            {k: r[k] for k in ('method', 'sample_id', 'epsilon_ratio')} for r in sequence['rows']
        ]
        sequence.update(
            expected_cases=36, finished_cases=36, protocol_sha256=reporter.U.identity(p)
        )
        result = reporter.summarize(primary, sequence, manifest, plan)
        self.assertEqual(result['primary']['scope'], primary['protocol']['scope'])
        self.assertEqual(result['primary']['source_visible_samples'], 6 * 3 * 60)
        self.assertNotIn('cloth', result['primary']['scope'])
        self.assertNotIn('240 frames', result['primary']['scope'])

    def test_frame_extensions_must_match_raw_result_and_supervisor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report, folder = frame_fixture(root)
            reporter.certify_frames(report, root)
            report['rows'][0]['frame_queries'][0]['repetitions'][0]['frame_seconds'] = 0.0001
            with self.assertRaisesRegex(ValueError, 'raw supervised'):
                reporter.certify_frames(report, root)

    def test_encoder_choice_metrics_must_match_both_raw_witnesses(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root / 'trials/000-encode'
            folder.mkdir(parents=True)
            row = dict(
                status='pass',
                metrics={'selected_label': 'MDZ', 'outer_candidate_rows': 4},
                encode_process={'trial_id': '000-encode'},
            )
            report = dict(rows=[row])
            for name in ('result.json', 'row.json'):
                (folder / name).write_text(json.dumps({'metrics': row['metrics']}))
            reporter.certify_metrics(report, root)
            for name in ('result.json', 'row.json'):
                with self.subTest(witness=name):
                    path = folder / name
                    original = path.read_text()
                    path.write_text(
                        json.dumps(
                            {'metrics': {'selected_label': 'ordering', 'outer_candidate_rows': 4}}
                        )
                    )
                    with self.assertRaisesRegex(ValueError, 'raw supervised'):
                        reporter.certify_metrics(report, root)
                    path.write_text(original)

    def test_multibound_table_labels_every_draco_row(self):
        primary, _, _ = fixture()
        groups = reporter.U.summarize(primary)['aggregates']
        table = reporter.primary_table([r for r in groups if r['method'] == 'mdz'], show_bound=True)
        self.assertIn('| ε / D0 | Frozen method |', table)
        for label in ('0.01%', '0.05%', '0.10%'):
            self.assertIn('| ' + label + ' |', table)

    def test_fully_matched_but_wrong_query_recipe_or_hash_is_rejected(self):
        for change in ('recipe', 'hash', 'audit-decode'):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                report, folder = frame_fixture(root)
                row = report['rows'][0]
                if change == 'recipe':
                    row['frame_queries'][0]['frame'] = 1
                if change == 'hash':
                    row['frame_queries'][0]['repetitions'][0]['frame_sha256'] = 'b' * 64
                if change == 'audit-decode':
                    row['extra_audit_decode']['decoded_sha256'] = 'b' * 64
                for name in ('result.json', 'row.json'):
                    (folder / name).write_text(
                        json.dumps(
                            dict(
                                frame_queries=row['frame_queries'],
                                extra_audit_decode=row['extra_audit_decode'],
                            )
                        )
                    )
                with self.assertRaises(ValueError):
                    reporter.certify_frames(report, root)

    def test_frame_statistic_is_mean_of_query_medians_not_pooled_repeat_median(self):
        report = dict(protocol=dict(methods={'sequence-whole': {}}, ratios=[0.0005]), rows=[])
        for i in range(6):
            report['rows'].append(
                dict(
                    method='sequence-whole',
                    epsilon_ratio=0.0005,
                    status='pass',
                    frame_queries=[
                        dict(repetitions=[dict(frame_seconds=x) for x in (1 + i, 2 + i, 100)])
                        for _ in range(5)
                    ],
                )
            )
        value = reporter.frame_groups(report)[0]['frame']
        self.assertEqual(value['queries'], 30)
        self.assertEqual(value['mean_milliseconds'], 4500)
        report['rows'][0]['status'] = 'failed'
        self.assertIsNone(reporter.frame_groups(report)[0]['frame'])

    def test_provenance_can_be_read_with_all_geometry_files_forbidden(self):
        # Reuse the tiny independent anime fixture only to construct metadata.
        spec = importlib.util.spec_from_file_location(
            'dt4d_data_test_fixtures', ROOT / 'tests/test_dt4d_data.py'
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            plan_path, plan = module.fixture(root)
            (root / 'frozen-plan.json').write_bytes(plan_path.read_bytes())
            (root / 'preparation-source.py').write_text('# preserved original source\n')
            manifest = dict(
                frozen_plan_sha256=reporter.U.digest(root / 'frozen-plan.json'),
                preparation_source_sha256=reporter.U.digest(root / 'preparation-source.py'),
            )
            (root / 'manifest.json').write_text(json.dumps(manifest))
            (root / 'source-freeze.json').write_text('{}\n')
            original = Path.open

            def guard(path, *args, **kwargs):
                if path.suffix in ('.anime', '.npy'):
                    raise AssertionError('Renderer opened source geometry')
                return original(path, *args, **kwargs)

            with patch.object(Path, 'open', guard):
                loaded, _, files = reporter.provenance(root)
            self.assertEqual(loaded, manifest)
            self.assertEqual(
                {name for name, _ in files},
                {
                    'manifest.json',
                    'frozen-plan.json',
                    'header-inventory.json',
                    'preparation-source.py',
                    'source-freeze.json',
                },
            )

    def test_final_source_freeze_binds_real_input_code_profiles_and_draco_config(self):
        primary, manifest, plan = fixture()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / 'manifest.json'
            path.write_text(json.dumps(manifest))
            primary['protocol']['data_manifest_sha256'] = reporter.U.digest(path)
            freeze = dict(
                schema=1,
                source_sha256=primary['protocol']['source_sha256'],
                frozen_input_plan_sha256=manifest['frozen_plan_sha256'],
                prepared_manifest_sha256=reporter.U.digest(path),
                methods_sha256=plan['author_config']['sha256'],
                cases={'primary': 216, 'indexed_sequence': 36, 'draco_supplement': 18},
                heldout='No real encoder ran on these fields before this freeze',
                at_utc='2026-11-04T09:36:51+00:00',
                draco_config_sha256='f' * 64,
            )
            frozen = root / 'source-freeze.json'
            frozen.write_text(json.dumps(freeze))
            entries = [('manifest.json', path), ('source-freeze.json', frozen)]
            draco = {'protocol': {'methods_config_sha256': 'f' * 64}}
            value = reporter.validate_source_freeze(primary, manifest, plan, entries, draco)
            self.assertEqual(value['at_utc'], freeze['at_utc'])
            for key, changed in [
                ('source_sha256', {'other.py': 'a' * 64}),
                ('prepared_manifest_sha256', 'a' * 64),
                ('methods_sha256', 'a' * 64),
                ('frozen_input_plan_sha256', 'a' * 64),
                ('draco_config_sha256', 'a' * 64),
                ('at_utc', '2026-11-04T09:36:51'),
            ]:
                altered = dict(freeze)
                altered[key] = changed
                frozen.write_text(json.dumps(altered))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    reporter.validate_source_freeze(primary, manifest, plan, entries, draco)

    def test_author_build_provenance_is_portable_without_being_called_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = root / 'original'
            original.mkdir()
            portable = root / 'portable'
            portable.mkdir()
            build = original / 'build.json'
            build.write_text('{"status":"built"}\n')
            config = original / 'methods.json'
            config.write_text(
                json.dumps({'build_evidence_sha256': {str(build): reporter.U.digest(build)}})
            )
            p = dict(
                methods_config_sha256=reporter.U.digest(config),
                evidence_sha256={
                    str(config): reporter.U.digest(config),
                    str(build): reporter.U.digest(build),
                },
            )
            entries = reporter.reference_config_inputs(original, p)
            self.assertEqual(len(entries), 2)
            self.assertTrue(entries[1][0].startswith('build-evidence/'))
            self.assertNotIn('calibration/', entries[1][0])
            for name, path, _, _ in entries:
                target = portable / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            shutil.rmtree(original)
            rebuilt = reporter.reference_config_inputs(portable, p)
            self.assertEqual(
                [(name, digest) for name, _, digest, _ in entries],
                [(name, digest) for name, _, digest, _ in rebuilt],
            )

    def test_draco_supplement_requires_final_mesh_profile_and_exact_primary(self):
        primary, _, _ = fixture()
        draco = copy.deepcopy(primary)
        draco['rows'] = [r for r in draco['rows'] if r['method'] == 'mdz']
        for row in draco['rows']:
            row['method'] = 'draco'
        p = draco['protocol']
        p['methods'] = {
            'draco': dict(
                module='benchmarks.draco_reference', author='draco', profile='mesh-id-qbound'
            )
        }
        p['authors'] = {'draco': {'binary': 'pinned'}}
        p['planned_cases'] = [
            {k: r[k] for k in ('method', 'sample_id', 'epsilon_ratio')} for r in draco['rows']
        ]
        p.update(primary_expected_cases=216, supplement_expected_cases=18)
        draco.update(expected_cases=18, finished_cases=18)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'report.json').write_text(json.dumps(primary))
            p['primary_report_sha256'] = reporter.U.digest(root / 'report.json')
            draco['protocol_sha256'] = reporter.U.identity(p)
            reporter.validate_draco(draco, primary, root)
            p['methods']['draco']['profile'] = 'sequential-id-qbound'
            draco['protocol_sha256'] = reporter.U.identity(p)
            with self.assertRaisesRegex(ValueError, 'declared per-frame profile'):
                reporter.validate_draco(draco, primary, root)

    def test_expanded_envelope_exposes_a_native_winner_outside_mdz_four(self):
        report, _, _ = fixture()
        row = next(
            r
            for r in report['rows']
            if r['method'] == 'native-bitplanes'
            and r['sample_id'] == '0'
            and r['epsilon_ratio'] == 0.0005
        )
        row['complete_bytes'] = 50
        row['archive_sha256'] = 'b' * 64
        for repeat in row['encode_repetitions']:
            repeat.update(complete_bytes=50, archive_sha256='b' * 64)
        result = reporter.catalogue_envelope(report)
        case = next(
            r for r in result['cases'] if r['sample_id'] == '0' and r['epsilon_ratio'] == 0.0005
        )
        pooled = next(r for r in result['groups'] if r['epsilon_ratio'] == 0.0005)
        self.assertEqual(case['best_passing_methods'], ['native-bitplanes'])
        self.assertEqual(case['selector_byte_regret'], 50)
        self.assertEqual(case['selector_byte_regret_percent'], 100)
        self.assertEqual(pooled['best_passing_complete_bytes'], 550)
        self.assertEqual(pooled['selector_complete_bytes'], 600)
        self.assertEqual(pooled['selector_byte_regret'], 50)
        self.assertAlmostEqual(pooled['selector_byte_regret_percent'], 100 * 50 / 550)
        self.assertNotIn('encode_seconds', pooled)

    def test_failed_candidate_cannot_win_envelope_and_selector_failure_has_null_regret(self):
        report, _, _ = fixture()
        failed = next(
            r
            for r in report['rows']
            if r['method'] == 'native-bitplanes'
            and r['sample_id'] == '0'
            and r['epsilon_ratio'] == 0.0005
        )
        failed.update(status='failed', complete_bytes=None)
        report.update(failed_cases=1, all_cases_passed=False)
        result = reporter.catalogue_envelope(report)
        case = next(
            r for r in result['cases'] if r['sample_id'] == '0' and r['epsilon_ratio'] == 0.0005
        )
        self.assertIn('native-bitplanes', case['failed_methods'])
        self.assertNotIn('native-bitplanes', case['best_passing_methods'])
        self.assertEqual(len(case['passing_methods']), 11)
        selector = next(
            r
            for r in report['rows']
            if r['method'] == 'selector-four'
            and r['sample_id'] == '0'
            and r['epsilon_ratio'] == 0.0005
        )
        selector.update(status='failed', complete_bytes=None)
        report['failed_cases'] = 2
        pooled = next(
            r for r in reporter.catalogue_envelope(report)['groups'] if r['epsilon_ratio'] == 0.0005
        )
        self.assertEqual(pooled['selector_passing_fields'], 5)
        self.assertIsNone(pooled['selector_complete_bytes'])
        self.assertIsNone(pooled['selector_byte_regret'])

    def test_missing_method_case_cannot_create_a_complete_catalogue_envelope(self):
        report, _, _ = fixture()
        report['rows'].pop()
        report['finished_cases'] -= 1
        with self.assertRaises(ValueError):
            reporter.catalogue_envelope(report)


if __name__ == '__main__':
    unittest.main()

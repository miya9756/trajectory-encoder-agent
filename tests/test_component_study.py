"""Finite component plans and independent evidence accounting, no real data/jobs."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
from benchmarks import component_study as study


def samples():
    return [
        dict(id=f'c{i}', split='calibration', initial_bbox_diagonal=1.0, raw_geometry_bytes=100)
        for i in range(3)
    ] + [
        dict(
            id=f'e{i}',
            split='evaluation',
            initial_bbox_diagonal=1.0 + i,
            raw_geometry_bytes=100,
            pilot_identity=dict(raw_bytes=40),
        )
        for i in range(6)
    ]


def rows(method='path-rerank', profile='k4', ratio=0.0005):
    return [
        dict(
            method=method,
            profile=profile,
            epsilon_ratio=ratio,
            epsilon=ratio * s['initial_bbox_diagonal'],
            sample_id=s['id'],
            split='evaluation',
            status='pass',
            complete_bytes=10 + i,
            cpu_seconds=0.1,
            process_wall_seconds=0.2,
            max_individual_process_rss_mib=10 + i,
            independent_audit=dict(
                rms_error=0.0001 * s['initial_bbox_diagonal'],
                max_error=0.0002 * s['initial_bbox_diagonal'],
                visible_samples=(i + 1) * 10,
                full_coverage=True,
                audit_passed=True,
            ),
        )
        for i, s in enumerate(samples()[3:])
    ]


class ComponentStudyContracts(unittest.TestCase):
    def test_modes_have_finite_distinct_plans_and_original_ratios(self):
        for mode, count, methods in [
            ('packing', 6, 2),
            ('pilot', 15, 3),
            ('sperr', 9, 2),
            ('models', 12, 4),
        ]:
            config = study.definitions(mode)
            cal = study.calibration_plan(samples(), config)
            self.assertEqual(len(cal), count)
            self.assertTrue(all(s['split'] == 'calibration' and q == 0.0005 for _, _, s, q in cal))
            selection = {
                m: dict(status='selected', profile=next(iter(p))) for m, p in config.items()
            }
            tasks = study.evaluation_plan(samples(), selection)
            self.assertEqual(len(tasks), methods * 18)
            self.assertEqual(len({(m, p, s['id'], q) for m, p, s, q in tasks}), len(tasks))
            self.assertEqual({q for *_, q in tasks}, {0.0001, 0.0005, 0.001})
            self.assertTrue(all(s['split'] == 'evaluation' for _, _, s, _ in tasks))
        with self.assertRaises(ValueError):
            study.definitions('unknown')

    def test_original_three_mode_definitions_remain_unchanged(self):
        expected = {
            'packing': {
                'native-auto': {'auto': dict(kind='packing', storage_layout='auto')},
                'native-bitplanes': {
                    'auto-bitplanes': dict(kind='packing', storage_layout='auto-bitplanes')
                },
            },
            'pilot': {
                'native-dp': {'dp-mixed': dict(kind='pilot-control', native_profile='dp-mixed')},
                'native-greedy': {
                    'greedy-mixed': dict(kind='pilot-control', native_profile='greedy-mixed')
                },
                'path-rerank': {f'k{k}': dict(kind='pilot-rerank', k_paths=k) for k in (1, 4, 8)},
            },
            'sperr': {
                'sperr-direct': {'planes-tn': dict(kind='sperr-direct')},
                'sperr-lattice': {
                    n: dict(kind='sperr-lattice', ordering_profile=n) for n in ('none', 'morton')
                },
            },
        }
        for mode, value in expected.items():
            self.assertEqual(study.definitions(mode), value)

    def test_models_has_exactly_84_fixed_paired_trials_without_storage_tuning(self):
        config = study.definitions('models')
        self.assertEqual(len(config), 4)
        self.assertTrue(all(len(profiles) == 1 for profiles in config.values()))
        methods = list(config)
        self.assertEqual(
            methods,
            [
                'mdz-lattice-legacy',
                'mdz-lattice-bitplanes',
                'combined-legacy',
                'combined-bitplanes',
            ],
        )
        settings = [next(iter(p.values())) for p in config.values()]
        self.assertEqual(
            [x['model_storage'] for x in settings],
            ['legacy', 'auto-bitplanes', 'legacy', 'auto-bitplanes'],
        )
        self.assertEqual(
            [x['model_profile'] for x in settings],
            ['lattice', 'lattice', 'morton-lattice', 'morton-lattice'],
        )
        selections = {m: dict(status='selected', profile=next(iter(p))) for m, p in config.items()}
        self.assertEqual(
            len(study.calibration_plan(samples(), config))
            + len(study.evaluation_plan(samples(), selections)),
            84,
        )

    def test_k_selection_uses_all_calibration_clips_and_pooled_bytes_only(self):
        config = {'path-rerank': study.definitions('pilot')['path-rerank']}
        cal = []
        for p, sizes in [('k1', (1, 1, 100)), ('k4', (20, 20, 20)), ('k8', (20, 20, 20))]:
            cal.extend(
                dict(
                    method='path-rerank',
                    profile=p,
                    split='calibration',
                    sample_id=f'c{i}',
                    status='pass',
                    complete_bytes=size,
                )
                for i, size in enumerate(sizes)
            )
        cal += rows(profile='k1')
        result = study.select_profiles(list(reversed(cal)), samples(), config)['path-rerank']
        self.assertEqual(result['profile'], 'k4')
        self.assertEqual(result['calibration_complete_bytes'], 60)
        bad = [r for r in cal if not (r['profile'] == 'k4' and r['sample_id'] == 'c2')]
        self.assertEqual(
            study.select_profiles(bad, samples(), config)['path-rerank']['profile'], 'k8'
        )
        failed = copy.deepcopy(cal)
        for r in failed:
            if r['split'] == 'calibration':
                r.update(status='budget_failure', complete_bytes=None)
        selection = study.select_profiles(failed, samples(), config)
        self.assertEqual(selection['path-rerank']['status'], 'ineligible')
        self.assertEqual(study.evaluation_plan(samples(), selection), [])

    def test_aggregate_counts_complete_packets_and_measured_normalized_rms(self):
        result = study.aggregate(rows(), samples(), 'path-rerank', 'k4', 0.0005)
        self.assertTrue(result['comparison_complete'])
        self.assertEqual(result['complete_bytes'], 75)
        self.assertEqual(result['raw_bytes'], 600)
        self.assertEqual(result['raw_to_complete_ratio'], 8.0)
        self.assertAlmostEqual(result['rms_percent_D0'], 0.01)
        self.assertAlmostEqual(result['max_over_epsilon'], 0.4)
        pilot = study.aggregate(rows(), samples(), 'path-rerank', 'k4', 0.0005, pilot=True)
        self.assertEqual(pilot['raw_bytes'], 240)
        self.assertIn('pilot only', pilot['observation_scope'])

    def test_partial_duplicate_wrong_clip_and_failed_rows_cannot_win(self):
        good = rows()
        failed = copy.deepcopy(good)
        failed[0].update(status='failed', complete_bytes=None)
        wrong = copy.deepcopy(good)
        wrong[0]['sample_id'] = 'other'
        for trial in (good[:-1], good + [good[0]], failed, wrong):
            out = study.aggregate(trial, samples(), 'path-rerank', 'k4', 0.0005)
            self.assertFalse(out['comparison_complete'])
            self.assertIsNone(out['complete_bytes'])
            self.assertIsNone(out['rms_percent_D0'])

    def test_other_methods_profiles_splits_and_ratios_do_not_leak(self):
        good = rows()
        extra = [
            dict(good[0], method='native-dp'),
            dict(good[0], profile='k8'),
            dict(good[0], split='calibration'),
            dict(good[0], epsilon_ratio=0.001),
        ]
        self.assertEqual(
            study.aggregate(good + extra, samples(), 'path-rerank', 'k4', 0.0005)['complete_bytes'],
            75,
        )

    def test_failed_attempt_cpu_is_charged_and_unknown_remains_unknown(self):
        trial = rows()
        trial[0].update(
            status='budget_failure',
            complete_bytes=None,
            cpu_seconds=None,
            max_individual_process_rss_mib=None,
        )
        result = study.aggregate(trial, samples(), 'path-rerank', 'k4', 0.0005)
        self.assertEqual(result['attempts'], 6)
        self.assertEqual(result['failed_attempts'], 1)
        self.assertEqual(result['unknown_cpu_attempts'], 1)
        self.assertIsNone(result['total_cpu_seconds'])
        self.assertAlmostEqual(result['known_cpu_seconds'], 0.5)
        self.assertAlmostEqual(result['total_process_wall_seconds'], 1.2)
        self.assertEqual(result['unknown_rss_attempts'], 1)
        self.assertIsNone(result['max_individual_process_rss_mib'])
        self.assertEqual(result['known_max_individual_process_rss_mib'], 15)

    def test_independent_audit_preserves_original_clock_faces_and_ids(self):
        x = np.zeros((3, 5, 3), np.float32)
        clock = np.arange(5, dtype=np.float64) + 3.0
        faces = np.array([[0, 1, 2]], np.uint32)
        ids = np.array([19, 2, 7], np.uint32)
        decoded = SimpleNamespace(
            positions=x.copy(), times=clock.copy(), triangles=faces.copy(), track_ids=ids.copy()
        )
        result = study.audit_record(x, clock, decoded, 0.01, faces=faces, ids=ids)
        self.assertTrue(result['full_coverage'])
        self.assertEqual(result['visible_samples'], 15)
        for key, value in [
            ('times', clock - 3),
            ('triangles', faces[:, ::-1]),
            ('track_ids', ids[::-1]),
            ('track_ids', ids.reshape(3, 1)),
            ('positions', x.astype(np.float64)),
        ]:
            bad = copy.deepcopy(decoded)
            setattr(bad, key, value)
            with self.assertRaises(ValueError):
                study.audit_record(x, clock, bad, 0.01, faces=faces, ids=ids)
        bad = copy.deepcopy(decoded)
        bad.positions[0, 2] = [0.008, 0.008, 0]
        with self.assertRaises(ValueError):
            study.audit_record(x, clock, bad, 0.01, faces=faces, ids=ids)
        bad.positions[0, 2] = np.nan
        with self.assertRaises(ValueError):
            study.audit_record(x, clock, bad, 0.01, faces=faces, ids=ids)
        source = x.copy()
        source[0, 2] = np.nan
        with self.assertRaises(ValueError):
            study.audit_record(source, clock, decoded, 0.01, faces=faces)
        with self.assertRaises(ValueError):
            study.audit_record(x, clock, decoded, float('nan'), faces=faces)

    def test_preflight_uses_complete_initial_mesh_not_full_sequence_box(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            seed = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], np.float32)
            x = np.broadcast_to(seed[:, None, :], (8, 240, 3)).copy()
            x[:, 100:] += 1000
            clock = np.arange(240, dtype=np.float64) / 60
            faces = np.array([[0, 1, 2], [1, 2, 3]], np.uint32)
            for name, array in [('X', x), ('times', clock), ('triangles', faces)]:
                np.save(folder / (name + '.npy'), array)
            common = dict(
                scenario='synthetic',
                shape=[8, 240, 3],
                faces=2,
                all_vertices_and_frames_retained=True,
                positions_path=str(folder / 'X.npy'),
                times_path=str(folder / 'times.npy'),
                triangles_path=str(folder / 'triangles.npy'),
                bbox_diagonal=10000.0,
                prepared_files={
                    n + '.npy': dict(sha256=study.runtime.sha(folder / (n + '.npy')))
                    for n in ('X', 'times', 'triangles')
                },
            )
            manifest = dict(
                status='complete',
                samples=[
                    dict(
                        common,
                        id=f's{i}',
                        split='calibration' if i < 3 else 'evaluation',
                        source_npz_sha256=f'{i:064x}',
                    )
                    for i in range(9)
                ],
            )
            result = study.prepare_samples(manifest)
            self.assertEqual(len(result), 9)
            for row in result:
                self.assertEqual(row['initial_bbox_diagonal'], float(np.hypot.reduce(np.ones(3))))
                self.assertLess(row['initial_bbox_diagonal'], 2.0)

    def test_frozen_pilot_normalization_cannot_be_replaced_by_window_scale(self):
        from benchmarks import cloth_mesh

        recipe = json.loads(
            (study.ROOT / 'docs/demos/cloth/round2/protocol/knot-pilot.json').read_text()
        )
        manifest = dict(status='complete', samples=[r['source_sample'] for r in recipe['samples']])
        first = recipe['samples'][0]
        checked = dict(
            shape=first['source_sample']['shape'],
            initial_bbox_diagonal=first['initial_bbox_diagonal'] * 2,
            raw_geometry_bytes=100,
        )
        with mock.patch.object(cloth_mesh, '_prepared_record', return_value=checked):
            with self.assertRaisesRegex(ValueError, 'normalization'):
                study.prepare_samples(manifest, recipe)

    def test_packet_bytes_are_checked_before_optional_decoder(self):
        metrics = dict(complete_bytes=3, audit_passed=True, full_coverage=True)
        study.packet_check(b'abc', metrics)
        for blob, record in [
            (bytearray(b'abc'), metrics),
            (b'abc', dict(metrics, complete_bytes=2)),
            (b'abc', dict(metrics, audit_passed=False)),
            (b'abc', dict(metrics, full_coverage=False)),
        ]:
            with self.assertRaises(ValueError):
                study.packet_check(blob, record)

    def test_limits_are_finite_serial_and_do_not_silently_expand(self):
        for mode in study.MODES:
            p = study.limits_for(mode)
            self.assertTrue(p['one_cpu'])
            self.assertEqual(p['trial_wall_seconds'], 90)
            self.assertEqual(p['trial_cpu_upper_bound_seconds'], 90)
            self.assertEqual(p['study_wall_seconds'], 1800)
            self.assertLessEqual(p['concurrent_effective_address_space_bytes'], 2 << 30)
            self.assertEqual(p['max_work_bytes'], (64 if mode == 'pilot' else 256) << 20)
        first = study.limits_for('packing')
        first['trial_wall_seconds'] = 1000
        self.assertEqual(study.limits_for('packing')['trial_wall_seconds'], 90)

    def test_models_worker_forwards_profile_and_storage_then_independently_replays(self):
        from benchmarks import cloth_mesh

        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            x = np.zeros((3, 2, 3), np.float32)
            clock = np.array([2.0, 3.0], np.float64)
            faces = np.array([[0, 1, 2]], np.uint32)
            for name, array in [('X', x), ('times', clock), ('faces', faces)]:
                np.save(folder / (name + '.npy'), array)
            sample = dict(
                id='fixture',
                split='calibration',
                initial_bbox_diagonal=1.0,
                positions_path=str(folder / 'X.npy'),
                times_path=str(folder / 'times.npy'),
                triangles_path=str(folder / 'faces.npy'),
            )
            for method, profiles in study.definitions('models').items():
                trial = folder / method
                trial.mkdir()
                profile = next(iter(profiles))
                definition = profiles[profile]
                blob = b'complete-fixture'
                metrics = dict(complete_bytes=len(blob), audit_passed=True, full_coverage=True)
                module = SimpleNamespace(
                    encode_candidate=mock.Mock(return_value=(blob, metrics)),
                    decode_archive=mock.Mock(
                        return_value=SimpleNamespace(
                            positions=x.copy(), times=clock.copy(), triangles=faces.copy()
                        )
                    ),
                )
                request = dict(
                    mode='models',
                    method=method,
                    profile=profile,
                    definition=definition,
                    sample=sample,
                    trial_dir=str(trial),
                    source_sha256={'fixture': 'same'},
                    evidence_sha256={},
                    epsilon_ratio=0.0005,
                    epsilon=0.0005,
                    author=dict(binary='pinned-mdz', author_commit='pinned-commit'),
                )
                request_path = trial / 'request.json'
                request_path.write_text(json.dumps(request))
                with mock.patch.object(study.runtime, 'install_limits'), mock.patch.object(
                    study, 'source_hashes', return_value={'fixture': 'same'}
                ), mock.patch.object(
                    cloth_mesh, '_prepared_record', return_value=dict(initial_bbox_diagonal=1.0)
                ), mock.patch.object(
                    study.importlib, 'import_module', return_value=module
                ) as importer:
                    self.assertEqual(study.worker(request_path), 0)
                importer.assert_called_once_with(
                    'trajectory_codec.author.reference_mdz_models'
                    if method.startswith('mdz-')
                    else 'trajectory_codec.author.reference_mdz_ordered_models'
                )
                kwargs = module.encode_candidate.call_args.kwargs
                self.assertEqual(kwargs['profile'], definition['model_profile'])
                self.assertEqual(kwargs['model_storage'], definition['model_storage'])
                module.decode_archive.assert_called_once()
                self.assertEqual(module.decode_archive.call_args.args, (blob,))
                row = json.loads((trial / 'result.json').read_text())
                self.assertTrue(row['independent_audit']['full_coverage'])
                self.assertEqual(row['independent_audit']['visible_samples'], 6)

    def test_mdz_ready_frozen_author_manifest_pin_and_profiles_are_required(self):
        from trajectory_codec.author import reference_mdz as mdz_reference

        with tempfile.TemporaryDirectory() as d:
            binary = Path(d) / 'mdz'
            binary.write_bytes(b'pinned-fixture')
            manifest = Path(d) / 'author.json'
            value = dict(
                status='ready-frozen',
                binary_sha256=study.runtime.sha(binary),
                author_commit=mdz_reference.AUTHOR_COMMIT,
                profiles=list(mdz_reference.PROFILES),
            )
            manifest.write_text(json.dumps(value))
            self.assertEqual(
                study.mdz_author(binary, manifest)['binary_sha256'], value['binary_sha256']
            )
            for update in (
                dict(status='failed'),
                dict(profiles=['other']),
                dict(author_commit='0' * 40),
                dict(binary_sha256='0' * 64),
            ):
                manifest.write_text(json.dumps(dict(value, **update)))
                with self.assertRaises(ValueError):
                    study.mdz_author(binary, manifest)

    def test_existing_author_manifest_without_status_is_verified_by_pin_and_digest(self):
        from trajectory_codec.author import reference_sperr as sperr_reference

        with tempfile.TemporaryDirectory() as d:
            binary = Path(d) / 'sperr2d'
            binary.write_bytes(b'pinned-fixture')
            manifest = Path(d) / 'author.json'
            value = dict(
                binary=str(binary),
                binary_sha256=study.runtime.sha(binary),
                author_commit=sperr_reference.AUTHOR_COMMIT,
                profiles=list(sperr_reference.PROFILES),
            )
            manifest.write_text(json.dumps(value))
            result = study.sperr_author(binary, manifest)
            self.assertEqual(result['binary_sha256'], value['binary_sha256'])
            binary.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                study.sperr_author(binary, manifest)

    def test_evidence_change_is_detected_without_importing_codecs(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'manifest.json'
            path.write_text('{}')
            record = {str(path): study.runtime.sha(path)}
            self.assertTrue(study.unchanged(record))
            path.write_text('{"changed":true}')
            self.assertFalse(study.unchanged(record))


if __name__ == '__main__':
    unittest.main()

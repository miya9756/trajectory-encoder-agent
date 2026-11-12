"""Retained evidence policies, counted identity framing and timing separation."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from benchmarks import field_archive_refresh as study
from benchmarks import field_archive_refresh_worker as worker
from benchmarks.field_audit import record_hash
from trajectory_codec import container
from trajectory_codec.mesh import mesh_topology_envelope
from trajectory_codec.mesh.mesh_archive import MeshRecord
from trajectory_agent.archive import decode_archive


def fixture(root):
    fields = {}
    for ds, count in (('growfields', 1), ('cloth', 6), ('dt4d', 6)):
        for i in range(count):
            sid = ds + str(i)
            fields[ds, sid] = dict(
                dataset=ds,
                sample_id=sid,
                field_id=ds + '-' + sid,
                source_shape=[4, 3, 3],
                source_dtype='<f4',
                record_scope='observed' if ds == 'growfields' else 'mesh',
                initial_bbox_diagonal=1.0,
                visibility=dict(visible_samples=12),
                topology=None,
                input_files={
                    'X.npy': dict(path=str(root / ds / sid / 'X.npy'), bytes=128, sha256='0' * 64)
                },
                semantic_files=dict(positions='X.npy'),
            )
    old_manifest = {'cases': []}
    old_summary = dict(all_cases_passed=True, protocol_sha256='a' * 64, rows=[])
    q = dict(max_error=0.00001, rms_error=0.000005, audit_passed=True, full_coverage=True)
    witness = dict(
        positions=dict(dtype='<f4', shape=[4, 3, 3], sha256='1' * 64),
        times=dict(dtype='<f8', shape=[3], sha256='2' * 64),
        valid=dict(dtype='|b1', shape=[4, 3], sha256='3' * 64),
        track_ids=dict(dtype='<u4', shape=[4], sha256='4' * 64),
        organ_labels=dict(dtype='<i4', shape=[4], sha256='5' * 64),
        triangles=None,
    )
    for (ds, sid), f in fields.items():
        for layout in ('gray', 'rgb'):
            for crf in (None, 0, 8, 16, 24, 32):
                cid = ds + '-' + sid + '-' + layout + '-' + str(crf)
                c = dict(
                    f,
                    case_id=cid,
                    sample_layout=layout,
                    crf=crf,
                    bit_depth=8,
                    variant_id=layout + str(crf),
                    original_max_error_ceiling=2.0 if ds == 'growfields' else 0.001,
                )
                old_manifest['cases'].append(c)
                old_summary['rows'].append(
                    dict(
                        case_id=cid,
                        status='pass',
                        sample_layout=layout,
                        bit_depth=8,
                        crf=crf,
                        archive_path=str(root / (cid + '.bin')),
                        complete_bytes=100,
                        archive_sha256='2' * 64,
                        exploration_epsilon=8.0,
                        reference_epsilon=2.0 if ds == 'growfields' else 0.001,
                        reference_pass=True,
                        independent_audit=q,
                        encode=dict(decoded_fields=witness),
                    )
                )
    inventory = dict(packets=[], protocols={'a' * 64: dict(report_path=str(root / 'report.json'))})
    rows = []

    def add(ds, sid, method, eps, ratio, cohort):
        i = len(inventory['packets'])
        path = str(root / (str(i) + '.bin'))
        p = dict(
            cohort=cohort,
            dataset=ds,
            sample_id=sid,
            method=method,
            epsilon=eps,
            epsilon_ratio=ratio,
            archive=dict(path=path, complete_bytes=100, sha256='3' * 64, verified=True),
            accepted_status='pass',
            protocol_sha256='a' * 64,
            historical_independent_audit=q,
        )
        inventory['packets'].append(p)
        r = dict(archive_path=path, warmup_decoded_sha256='4' * 64)
        if cohort != 'mesh-baselines':
            r['encode'] = dict(
                decoded_fields={k: v for k, v in witness.items() if k != 'triangles'}
                if cohort == 'grow-safe-plain-baselines'
                else witness
            )
        rows.append(r)

    for ds, sid in fields:
        if ds != 'growfields':
            for method in study.MESH_METHODS:
                for ratio in study.MESH_RATIOS:
                    add(ds, sid, method, ratio, ratio, 'mesh-baselines')
    for ds, sid in fields:
        if ds == 'growfields':
            for method in ('native-temporal', 'hrtc'):
                for eps in study.GROW_EPSILONS:
                    add(ds, sid, method, eps, None, 'grow-safe-plain-baselines')
    for ds, sid in fields:
        add(
            ds,
            sid,
            'plas-hevc-native12',
            2.0 if ds == 'growfields' else 0.001,
            None if ds == 'growfields' else 0.001,
            'native12-lossless-controls',
        )
    (root / 'report.json').write_text(json.dumps(dict(rows=rows)))
    inventory['protocols']['a' * 64]['report_sha256'] = study.sha(root / 'report.json')
    return inventory, old_summary, old_manifest


class RefreshContracts(unittest.TestCase):
    def test_exact839_retained_cases_and_separate13_fresh_gpu_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = fixture(Path(tmp))
            cases = study.prepare_cases(*inputs)
            self.assertEqual(len(cases), 839)
            self.assertEqual(len({c['case_id'] for c in cases}), 839)
            self.assertEqual(sum(c['cohort'] == 'native8-retained' for c in cases), 156)
            c = next(c for c in cases if c['cohort'] == 'native8-retained')
            self.assertEqual(c['epsilon'], 8.0)
            self.assertIn(c['reference_epsilon'], (0.001, 2.0))
            fresh = study.prepare_cases(*inputs, mode='byteplanes-v4')
            self.assertEqual(len(fresh), 13)
            self.assertTrue(all(c['old_packet'] is None for c in fresh))
            self.assertEqual({c['epsilon'] for c in fresh}, {0.5, 0.0005})
            self.assertEqual(
                study.limits_for('retained')['worker_hard_address_space_bytes'], 2 << 30
            )
            self.assertEqual(
                study.limits_for('byteplanes-v4')['worker_hard_address_space_bytes'], 8 << 30
            )

    def test_tail179_validates_full839_and_preserves_original_ids_order_and_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            inputs = fixture(Path(tmp))
            full = study.prepare_cases(*inputs)
            tail = study.prepare_cases(*inputs, case_slice='tail179')
            self.assertEqual(len(tail), 179)
            self.assertEqual(tail, full[660:])
            self.assertEqual([c['original_universe_index'] for c in tail], list(range(660, 839)))
            self.assertEqual([c['case_id'] for c in tail], [c['case_id'] for c in full[660:]])
            self.assertEqual(tail[0]['case_id'], 'retained-660')
            self.assertTrue(any(c['case_id'].startswith('retained-growfields-') for c in tail[23:]))
            self.assertTrue(
                all(c['historical_witness']['kind'] == 'observed-five-fields-v1' for c in tail[:10])
            )
            inputs[0]['packets'][0]['method'] = 'not-an-original-method'
            with self.assertRaisesRegex(ValueError, 'mesh catalogue'):
                study.prepare_cases(*inputs, case_slice='tail179')
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                study.prepare_cases(*inputs, mode='byteplanes-v4', case_slice='tail179')

    def test_explicit_observed_five_field_witness_checks_every_recorded_byte_and_absent_topology(
        self,
    ):
        record = SimpleNamespace(
            positions=np.zeros((2, 3, 3), np.float32),
            times=np.array([-0.0, 0.4, 2.0], dtype='<f8'),
            valid=np.ones((2, 3), bool),
            track_ids=np.arange(2, dtype='<u4'),
            organ_labels=np.array([-1, 2], dtype='<i4'),
        )
        actual = record_hash(record)[1]
        old = {k: v for k, v in actual.items() if k != 'triangles'}
        witness = study._witness(dict(encode=dict(decoded_fields=old)), 'grow-safe-plain-baselines')
        self.assertEqual(witness['kind'], 'observed-five-fields-v1')
        self.assertNotIn('triangles', witness['fields'])
        self.assertEqual(worker.assert_historical_witness(record, witness), actual)
        for name in study.OBSERVED_WITNESS_FIELDS:
            changed = copy.deepcopy(record)
            getattr(changed, name).flat[0] = False if name == 'valid' else 7
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'five-field'):
                worker.assert_historical_witness(changed, witness)
        changed = copy.deepcopy(record)
        changed.triangles = np.array([[0, 1, 0]], dtype='<u4')
        with self.assertRaisesRegex(ValueError, 'five-field'):
            worker.assert_historical_witness(changed, witness)
        for bad in ({k: v for k, v in old.items() if k != 'organ_labels'}, dict(old, unknown=None)):
            with self.assertRaises(ValueError):
                worker.assert_historical_witness(
                    record, dict(kind='observed-five-fields-v1', fields=bad)
                )
        with self.assertRaises(ValueError):
            worker.assert_historical_witness(record, dict(kind='record-fields-v1', fields=old))
        with self.assertRaises(ValueError):
            study._witness(dict(encode=dict(decoded_fields=old)), 'native12-lossless-controls')

    def test_missing_duplicate_quality_and_changed_source_fail_plan_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            inv, summary, manifest = fixture(Path(tmp))
            bad = copy.deepcopy(summary)
            bad['rows'][0]['status'] = 'failed'
            with self.assertRaises(ValueError):
                study.prepare_cases(inv, bad, manifest)
            bad = copy.deepcopy(manifest)
            bad['cases'][1]['source_dtype'] = '<f8'
            with self.assertRaisesRegex(ValueError, 'source identity'):
                study.prepare_cases(inv, summary, bad)
            cases = study.prepare_cases(inv, summary, manifest)
            cases[-1]['crf'] = 123
            with self.assertRaisesRegex(ValueError, 'coverage'):
                study.validate_cases(cases, 'retained')
            cases = study.prepare_cases(inv, summary, manifest)
            grow = next(c for c in cases if c['cohort'] == 'grow-safe-plain-baselines')
            grow.update(dataset='cloth', sample_id='cloth0')
            with self.assertRaisesRegex(ValueError, 'GrowFields'):
                study.validate_cases(cases, 'retained')
            for key, value in (('sample_layout', 'rgb'), ('crf', 24), ('reference_epsilon', 3.0)):
                bad = copy.deepcopy(summary)
                bad['rows'][0][key] = value
                with self.assertRaisesRegex(ValueError, 'policy differs'):
                    study.prepare_cases(inv, bad, manifest)

    def test_source_and_packet_copies_share_one_workspace_cap(self):
        case = dict(
            input_files={'x': dict(bytes=32 << 20)},
            semantic_files=dict(positions='x'),
            old_packet=dict(bytes=16 << 20),
        )
        with self.assertRaises(MemoryError):
            study.workspace_admission(case)
        case['old_packet']['bytes'] = 1 << 20
        self.assertLess(study.workspace_admission(case), 256 << 20)

    def test_output_is_disjoint_from_source_packet_evidence_and_implementation_before_mkdir(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            'numpy.load', side_effect=AssertionError('array loaded')
        ):
            root = Path(tmp)
            protected = [
                root / 'inputs/field',
                root / 'preserved/study/trials/000',
                root / 'history/study',
                root / 'product',
            ]
            inventory = root / 'new-round/validation/baseline-inventory.json'
            fresh = root / 'new-round/validation/fresh-study'
            study.require_disjoint_output(fresh, protected, protected_files=(inventory,))
            self.assertFalse(fresh.exists())
            for original in protected:
                for output in (original, original / 'new-study', original.parent):
                    existed = output.exists()
                    with self.subTest(output=output), self.assertRaisesRegex(
                        ValueError, 'overlaps original'
                    ):
                        study.require_disjoint_output(
                            output, protected, protected_files=(inventory,)
                        )
                    self.assertEqual(output.exists(), existed)
            with self.assertRaisesRegex(ValueError, 'metadata file'):
                study.require_disjoint_output(
                    inventory.parent, protected, protected_files=(inventory,)
                )

    def test_metadata_changed_after_load_cannot_be_rebound_before_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch(
            'numpy.load', side_effect=AssertionError('array loaded')
        ):
            root = Path(tmp)
            inventory = root / 'inventory.json'
            manifest = root / 'manifest.json'
            summary = root / 'summary.json'
            protocol = root / 'protocol.json'
            output = root / 'fresh'
            inventory.write_text('{"protocols":{}}')
            manifest.write_text('{}')
            protocol.write_text(json.dumps(dict(manifest_sha256=study.sha(manifest))))
            summary.write_text(json.dumps(dict(protocol_sha256=study.sha(protocol))))
            args = SimpleNamespace(
                mode='retained',
                inventory=inventory,
                native8_summary=summary,
                native8_manifest=manifest,
                native8_protocol=protocol,
                output=output,
            )

            def mutate(*a, **kw):
                inventory.write_text('{"changed":true}')
                return []

            with mock.patch.object(study, 'prepare_cases', side_effect=mutate):
                with self.assertRaisesRegex(ValueError, 'Pinned file changed'):
                    study.prepare(args)
            self.assertFalse(output.exists())

    def test_counted_framing_preserves_geometry_clock_and_restores_exact_faces(self):
        x = np.arange(36, dtype=np.float32).reshape(4, 3, 3)
        clock = np.array([-0.0, 0.4, 2.0], dtype='<f8')
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype='<i4')
        inner = container.pack(
            dict(payload=np.arange(12, dtype=np.uint8)),
            dict(
                schema=1,
                kind='fixed-topology-mesh',
                shape=[4, 3, 3],
                dtype='<f4',
                full_coverage=True,
            ),
            compression='none',
        )
        original = MeshRecord(x, clock, faces.astype('<u4'), {})
        fields = record_hash(original)[1]
        witness = dict(kind='legacy-mesh-arrays-v1', sha256=worker.legacy_mesh_digest(original))
        worker.assert_historical_witness(original, witness)
        worker.assert_face_values(original, faces)
        final = mesh_topology_envelope.wrap(inner, faces)
        self.assertGreater(len(final), len(inner))
        with mock.patch(
            'trajectory_codec.mesh.mesh_archive.unpack_mesh', return_value=original
        ), mock.patch.object(
            worker, 'source_arrays', side_effect=AssertionError('source arrays read during decode')
        ):
            record = decode_archive(final)
        self.assertEqual(
            worker.position_time_identity(record_hash(record)[1]),
            worker.position_time_identity(fields),
        )
        self.assertEqual(record.triangles.dtype, faces.dtype)
        self.assertEqual(record.triangles.tobytes(), faces.tobytes())
        values = dict(positions=x, times=clock, triangles=faces, valid=np.ones((4, 3), bool))
        case = dict(
            record_scope='mesh',
            source_dtype='<f4',
            epsilon=0.01,
            reference_epsilon=0.01,
            initial_bbox_diagonal=1.0,
            visibility=dict(visible_samples=12),
            historical_quality=dict(max_error=0.0, rms_error=0.0),
        )
        self.assertTrue(worker.audit(values, record, case)['exact_original_topology'])
        with self.assertRaisesRegex(ValueError, 'topology dtype'):
            worker.audit(values, original, case)
        changed = faces.copy()
        changed[0] = [0, 2, 3]
        with self.assertRaisesRegex(ValueError, 'topology values'):
            worker.assert_face_values(original, changed)
        changed_record = MeshRecord(x.copy(), clock, faces, {})
        changed_record.positions[0, 0, 0] += 1
        with self.assertRaises(ValueError):
            worker.assert_historical_witness(changed_record, witness)

    def test_quality_unchanged_and_strict_cap_remain_independent(self):
        worker.assert_quality_unchanged(
            dict(max_error=1.0, rms_error=0.5), dict(max_error=1.0, rms_error=0.5), 1.0
        )
        with self.assertRaises(ValueError):
            worker.assert_quality_unchanged(
                dict(max_error=1.01, rms_error=0.5), dict(max_error=1.0, rms_error=0.5), 1.0
            )
        quality = dict(audit_passed=True, full_coverage=True, max_error=0.1, rms_error=0.02)
        case = dict(
            record_scope='mesh',
            epsilon=10.0,
            reference_epsilon=0.001,
            initial_bbox_diagonal=1.0,
            historical_quality=quality,
            historical_reference_pass=False,
        )
        with mock.patch.object(worker, 'full_audit', return_value=dict(quality)):
            self.assertFalse(worker.audit({}, None, case)['reference_pass'])
            case['historical_reference_pass'] = True
            with self.assertRaisesRegex(ValueError, 'pass/fail'):
                worker.audit({}, None, case)

    def test_retained_timings_never_relabel_historical_encoding(self):
        case = dict(
            case_id='r',
            field_id='f',
            dataset='cloth',
            sample_id='s',
            method='mdz',
            cohort='mesh-baselines',
            epsilon=0.01,
            reference_epsilon=0.01,
            visibility=dict(visible_samples=12),
            initial_bbox_diagonal=1.0,
            old_packet=dict(sha256='a' * 64),
        )
        identity = dict(positions={'sha256': 'b' * 64}, times={'sha256': 'c' * 64})
        formed = dict(
            status='pass',
            complete_bytes=100,
            archive_sha256='d' * 64,
            position_time_identity=identity,
            adaptation_seconds=0.03,
            verified_encode_seconds=99.0,
        )
        decoded = dict(
            status='pass',
            position_time_identity=identity,
            decode_seconds=0.02,
            independent_audit=dict(
                max_error=0.001, rms_error=0.0005, reference_pass=True, exact_original_topology=True
            ),
        )
        row = study.combine(case, formed, decoded)
        self.assertIsNone(row['verified_encode_seconds'])
        self.assertEqual(row['adaptation_seconds'], 0.03)
        self.assertEqual(row['sourcefree_decode_seconds'], 0.02)
        self.assertTrue(row['exact_original_topology'])
        decoded['position_time_identity'] = {}
        with self.assertRaises(ValueError):
            study.combine(case, formed, decoded)

    def test_immutable_binding_uses_original_expected_protocol_digest(self):
        with mock.patch.object(study, 'verify_study_binding') as binding, mock.patch.object(
            study, 'verify_files'
        ) as verify:
            study.verify_binding(
                dict(dependency_files=[]),
                'root',
                dict(input_files={}, old_packet=None),
                protocol_sha256='initial',
            )
        self.assertEqual(binding.call_args.kwargs['protocol_sha256'], 'initial')
        verify.assert_called_once_with([])

    def test_parent_guard_keeps_snapshot_checks_without_duplicate_dependency_hashes(self):
        with mock.patch.object(study, 'verify_study_binding') as binding, mock.patch.object(
            study, 'verify_files'
        ) as verify:
            study.verify_controller_binding({}, 'root', protocol_sha256='initial')
        self.assertEqual(binding.call_args.kwargs['protocol_sha256'], 'initial')
        verify.assert_not_called()

    def test_active_writer_ledger_counts_new_sealed_phases_cache_and_parent_replacements(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'manifest.json').write_bytes(b'initial')
            ledger = study.StudyDiskLedger(root, study.limits_for('retained'))
            for index in range(2):
                phase = root / 'trials' / str(index)
                ledger.begin(phase)
                (phase / 'scratch').mkdir(parents=True)
                (phase / 'scratch/raw').write_bytes(b'active' * 3)
                (phase / 'result.json').write_bytes(b'{}')
                (root / 'cache/numba').mkdir(parents=True, exist_ok=True)
                (root / 'cache/numba' / str(index)).write_bytes(b'jit')
                self.assertEqual(ledger.total(), study.disk_inventory(root, max_entries=24000))
                (phase / 'scratch/raw').unlink()
                (phase / 'row.json').write_bytes(b'accepted')
                ledger.seal()
                self.assertIsNone(ledger.active)
                (root / 'summary.json').write_bytes(b'case' + bytes(index + 1))
                ledger.parent_write('summary.json')
                self.assertEqual(ledger.reconcile(), study.disk_inventory(root, max_entries=24000))
            (root / 'summary.json').write_bytes(b'smaller')
            ledger.parent_write('summary.json')
            self.assertEqual(ledger.reconcile(), study.disk_inventory(root, max_entries=24000))

    def test_active_ledger_rejects_entry_byte_link_and_unexpected_writer_violations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger = study.StudyDiskLedger(root, study.limits_for('retained'))
            phase = root / 'trials/0'
            ledger.begin(phase)
            phase.mkdir(parents=True)
            (phase / 'data').write_bytes(b'x')
            with mock.patch.object(study, 'MAX_DISK_ENTRIES', 2), self.assertRaises(MemoryError):
                ledger.total()
            ledger.limits = dict(
                ledger.limits, study_disk_cap_bytes=ledger.limits['transient_disk_reserve_bytes']
            )
            with self.assertRaises(MemoryError):
                ledger.total()
            ledger.limits = study.limits_for('retained')
            (phase / 'link').symlink_to(phase / 'data')
            with self.assertRaisesRegex(ValueError, 'symlink'):
                ledger.total()
            (phase / 'link').unlink()
            ledger.seal()
            (root / 'unexpected').write_bytes(b'outside declared writers')
            with self.assertRaisesRegex(ValueError, 'Unexpected writes'):
                ledger.reconcile()

    def test_ledger_reserves_atomic_metadata_entry_without_changing_byte_reserve(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'summary.json').write_bytes(b'{}')
            ledger = study.StudyDiskLedger(root, study.limits_for('retained'))
            self.assertEqual(ledger.total()['entries'], 1)
            with mock.patch.object(study, 'MAX_DISK_ENTRIES', 1), self.assertRaisesRegex(
                MemoryError, 'atomic metadata reserve'
            ):
                ledger.total()
            self.assertEqual(ledger.limits['transient_disk_reserve_bytes'], 128 << 20)

    def test_run_preserves_original_error_when_active_scope_cannot_be_inventoried(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            study.os.environ, {}, clear=False
        ):
            out = Path(tmp) / 'study'
            args = SimpleNamespace(mode='retained', output=out)
            original = ValueError('original malformed writer failure')

            def prepare(_):
                out.mkdir()
                protocol = dict(limits=study.limits_for('retained'))
                study.dump(out / 'protocol.json', protocol)
                study.dump(out / 'manifest.json', dict(cases=[dict(case_id='bad')]))
                return protocol

            def broken(*a, **kw):
                ledger = kw['disk_ledger']
                folder = out / 'trials/bad'
                ledger.begin(folder)
                folder.mkdir(parents=True)
                (folder / 'forbidden-link').symlink_to(out / 'manifest.json')
                raise original

            with mock.patch.object(study, 'prepare', side_effect=prepare), mock.patch.object(
                study, 'install_limits'
            ), mock.patch.object(study.fcntl, 'flock'), mock.patch.object(
                study, 'execute_phase', side_effect=broken
            ):
                with self.assertRaises(ValueError) as caught:
                    study.run(args)
            self.assertIs(caught.exception, original)
            summary = study.load(out / 'summary.json')
            final = study.load(out / 'supervisor-final.json')
            self.assertEqual(summary['status'], 'failed')
            self.assertFalse(summary['all_cases_passed'])
            self.assertFalse(summary['disk_inventory_known'])
            self.assertIsNone(summary['disk_bytes'])
            self.assertIn('symlink', summary['coordinator_ledger_error'])
            self.assertEqual(final['original_failure']['message'], str(original))
            self.assertFalse(final['disk_inventory_known'])

    def test_coordinator_gracefully_stops_before_cpu_hard_cap(self):
        with mock.patch.object(study, 'parent_cpu_seconds', return_value=230.0), mock.patch.object(
            study.resource, 'getrlimit', return_value=(240, 240)
        ):
            with self.assertRaisesRegex(TimeoutError, 'CPU reserve'):
                study.check_parent_cpu()

    def test_supervisor_budget_failure_records_no_accepted_bytes_or_invented_resources(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            study, 'verify_controller_binding'
        ), mock.patch.object(study, 'disk_bytes', return_value=0), mock.patch.object(
            study, 'execute_worker', side_effect=TimeoutError('case cap')
        ):
            out = Path(tmp)
            protocol = dict(limits=study.limits_for('retained'))
            row = study.execute_phase(
                out,
                protocol,
                dict(case_id='r'),
                0,
                'adapt',
                time.monotonic() + 1,
                protocol_sha256='initial',
            )
            self.assertEqual(row['status'], 'budget_failure')
            self.assertIsNone(row['complete_bytes'])
            self.assertNotIn('cpu_seconds', row)
            self.assertEqual(
                row['resource_measurement_missing_reason'],
                'supervisor_budget_stop_final_total_unknown',
            )

    def test_static_controller_imports_no_numerical_or_gpu_backend(self):
        script = """import importlib.abc,sys
class Block(importlib.abc.MetaPathFinder):
 def find_spec(self,name,path=None,target=None):
  if name.split('.')[0] in ('numpy','scipy','numba','torch','plas'):raise AssertionError(name)
sys.meta_path.insert(0,Block())
import benchmarks.field_archive_refresh
"""
        result = subprocess.run(
            [sys.executable, '-c', script], capture_output=True, text=True, timeout=15
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()

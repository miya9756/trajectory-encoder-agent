"""Metadata-only continuation safeguards; no arrays, encoders or real jobs."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

p = Path(__file__).resolve().parents[1] / 'scripts/continue_unified.py'
spec = importlib.util.spec_from_file_location('continuation_driver', p)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def fixture(base):
    original = base / 'original'
    original.mkdir()
    continued = base / 'continued'
    continued.mkdir()
    for folder in (original, continued):
        (folder / 'measured-source.zip').write_bytes(b'unchanged numerical source snapshot')
    (continued / 'orchestration-driver.py').write_bytes(b'measured external driver')
    sample = dict(id='clip', initial_bbox_diagonal=2.0)
    protocol = dict(
        planned_cases=[
            dict(method=name, sample_id='clip', epsilon_ratio=0.0005) for name in ('a', 'b')
        ],
        methods={name: dict(module='frozen.' + name) for name in ('a', 'b')},
        authors={},
        source_sha256={'frozen': 'identity'},
        samples=[sample],
        limits=dict(one_cpu=True, trial_wall_seconds=90),
        measured_source_zip_sha256=driver.sha(original / 'measured-source.zip'),
    )

    def phase(folder, name, which, status='pass', cpu=0.1, authoritative=True):
        leaf = folder / 'trials' / f'{name}-{which}'
        leaf.mkdir(parents=True)
        q = dict(
            method=name,
            sample=sample,
            epsilon_ratio=0.0005,
            epsilon=0.001,
            phase=which,
            profile=which,
            source_sha256=protocol['source_sha256'],
            definition=protocol['methods'][name],
            authors={},
        )
        driver.dump(leaf / 'request.json', q)
        row = dict(
            method=name,
            sample_id='clip',
            epsilon_ratio=0.0005,
            epsilon=0.001,
            profile=which,
            status=status,
            process_returncode=0 if status == 'pass' else 2,
            process_wall_seconds=0.4,
            cpu_seconds=cpu,
            max_individual_process_rss_mib=20.0,
            trial_id=leaf.name,
            complete_bytes=5 if status == 'pass' else None,
            independent_audit=dict(audit_passed=True, full_coverage=True, max_error=0.0001),
            **{
                which + '_repetitions': [
                    {('verified_encode_seconds' if which == 'encode' else 'decode_seconds'): 0.1}
                    for _ in range(3)
                ]
            },
        )
        if which == 'encode':
            (leaf / 'archive.bin').write_bytes(b'first')
            row.update(
                archive_path=str(leaf / 'archive.bin'),
                archive_sha256=driver.sha(leaf / 'archive.bin'),
            )
        driver.dump(leaf / 'result.json', row)
        if authoritative:
            driver.dump(leaf / 'row.json', row)
        return row

    bad = phase(original, 'a', 'encode', 'budget_failure', cpu=0.1)
    enc = phase(original, 'b', 'encode', cpu=0.2)
    dec = phase(continued, 'b', 'decode', cpu=0.3)
    firstrow = dict(
        method='a',
        sample_id='clip',
        epsilon_ratio=0.0005,
        epsilon=0.001,
        status='failed',
        complete_bytes=None,
        encode_process=dict(trial_id=bad['trial_id']),
        decode_process=None,
    )
    first = dict(
        status='incomplete',
        protocol=protocol,
        protocol_sha256=driver.identity(protocol),
        rows=[firstrow],
        elapsed_seconds=2600.0,
    )
    driver.dump(original / 'protocol.json', protocol)
    driver.dump(original / 'report.json', first)
    secondprotocol = dict(
        protocol,
        original_report_sha256=driver.sha(original / 'report.json'),
        orchestration_driver_sha256=driver.sha(continued / 'orchestration-driver.py'),
    )
    secondrow = dict(
        method='b',
        sample_id='clip',
        epsilon_ratio=0.0005,
        epsilon=0.001,
        status='pass',
        complete_bytes=5,
        encode_process=dict(trial_id=enc['trial_id']),
        decode_process=dict(trial_id=dec['trial_id']),
        phase_paths=dict(
            encode=str((original / 'trials' / enc['trial_id']).resolve()),
            decode=str((continued / 'trials' / dec['trial_id']).resolve()),
        ),
    )
    second = dict(
        status='complete',
        protocol=secondprotocol,
        protocol_sha256=driver.identity(secondprotocol),
        rows=[secondrow],
        elapsed_seconds=5.0,
        source_unchanged=True,
        evidence_unchanged=True,
    )
    driver.dump(continued / 'protocol.json', secondprotocol)
    driver.dump(continued / 'report.json', second)
    return original, continued, first, second, phase


class ContinuationMetadata(unittest.TestCase):
    def test_completed_failures_are_excluded_from_pending_and_duplicates_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, first, _, _ = fixture(Path(d))
            completed = driver.completed_map(first)
            self.assertEqual(set(completed), {('a', 'clip', 0.0005)})
            self.assertEqual(
                [k for k in driver.planned_map(first['protocol']) if k not in completed],
                [('b', 'clip', 0.0005)],
            )
            duplicate = copy.deepcopy(first)
            duplicate['rows'] += duplicate['rows']
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                driver.completed_map(duplicate)

    def test_assembly_is_disjoint_preserves_original_and_charges_reused_phase_once(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            original, continued, first, _, _ = fixture(base)
            before = (original / 'report.json').read_bytes()
            out = driver.assemble(original, continued, base / 'combined')
            self.assertEqual((original / 'report.json').read_bytes(), before)
            self.assertEqual(out['status'], 'complete')
            self.assertFalse(out['all_cases_passed'])
            self.assertEqual(out['finished_cases'], 2)
            self.assertEqual(out['failed_cases'], 1)
            self.assertEqual(out['execution_costs']['phase_count'], 3)
            self.assertAlmostEqual(out['execution_costs']['total_cpu_seconds'], 0.6)
            self.assertEqual(out['summed_segment_elapsed_seconds'], 2605.0)
            self.assertEqual(len(out['execution_segments']), 2)
            self.assertEqual(
                out['rows'][1]['phase_paths']['encode'],
                str((original / 'trials/b-encode').resolve()),
            )

    def test_overlapping_cases_never_replace_completed_failure(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            original, continued, first, second, _ = fixture(base)
            second['rows'].append(copy.deepcopy(first['rows'][0]))
            driver.dump(continued / 'report.json', second)
            with self.assertRaisesRegex(ValueError, 'overlaps'):
                driver.assemble(original, continued, base / 'combined')

    def test_orphan_producer_snapshot_never_supplies_final_cpu_or_acceptance(self):
        with tempfile.TemporaryDirectory() as d:
            original, _, first, _, phase = fixture(Path(d))
            leaf = original / 'trials/b-encode'
            (leaf / 'row.json').unlink()
            records, all_phases = driver.inventory(original, first['protocol'])
            orphan = records[(('b', 'clip', 0.0005), 'encode')]
            self.assertFalse(driver.accepted_phase(orphan))
            with self.assertRaises(ValueError):
                driver.validate_reusable(orphan, 'encode')
            costs = driver.costs(all_phases)
            self.assertEqual(costs['unknown_cpu_phases'], 1)
            self.assertIsNone(costs['total_cpu_seconds'])
            self.assertAlmostEqual(costs['known_cpu_seconds'], 0.1)
            self.assertEqual(costs['phases'][1]['producer_snapshot']['cpu_seconds'], 0.2)

    def test_reuse_requires_exact_complete_archive_and_all_repetitions(self):
        with tempfile.TemporaryDirectory() as d:
            original, _, first, _, _ = fixture(Path(d))
            records, _ = driver.inventory(original, first['protocol'])
            entry = records[(('b', 'clip', 0.0005), 'encode')]
            self.assertEqual(driver.validate_reusable(entry, 'encode')['complete_bytes'], 5)
            (original / 'trials/b-encode/archive.bin').write_bytes(b'other')
            with self.assertRaisesRegex(ValueError, 'archive changed'):
                driver.validate_reusable(entry, 'encode')

    def test_authoritative_epsilon_must_match_frozen_request(self):
        with tempfile.TemporaryDirectory() as d:
            original, _, first, _, _ = fixture(Path(d))
            path = original / 'trials/b-encode/row.json'
            row = json.loads(path.read_text())
            row['epsilon'] *= 2
            driver.dump(path, row)
            with self.assertRaisesRegex(ValueError, 'Supervisor record identity'):
                driver.inventory(original, first['protocol'])

    def test_assembly_rejects_hardware_or_runtime_changes(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            original, continued, first, second, _ = fixture(base)
            second['protocol']['hardware'] = dict(
                affinity=[999], runtime_versions={'numpy': 'different'}
            )
            second['protocol_sha256'] = driver.identity(second['protocol'])
            driver.dump(continued / 'report.json', second)
            with self.assertRaisesRegex(ValueError, 'numerical protocol identity'):
                driver.assemble(original, continued, base / 'combined')

    def test_changed_frozen_metadata_or_original_report_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            original, continued, first, second, _ = fixture(base)
            qpath = original / 'trials/b-encode/request.json'
            q = json.loads(qpath.read_text())
            q['definition'] = {}
            driver.dump(qpath, q)
            with self.assertRaisesRegex(ValueError, 'frozen numerical'):
                driver.inventory(original, first['protocol'])
            first['elapsed_seconds'] += 1
            driver.dump(original / 'report.json', first)
            with self.assertRaisesRegex(ValueError, 'Original report changed'):
                driver.assemble(original, continued, base / 'combined')


if __name__ == '__main__':
    unittest.main()

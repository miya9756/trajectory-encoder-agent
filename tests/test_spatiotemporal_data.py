import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from benchmarks.spatiotemporal import datasets
from benchmarks.spatiotemporal.run import validate_freeze


class FreshHoldoutContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def _selection_inputs(self):
        roots = {}
        previous = {}
        for dataset in datasets.DEFAULT_ROOTS:
            root = self.root / dataset
            root.mkdir()
            roots[dataset] = root
            total = 527 if dataset == 'kubric' else 5
            suffix = '.npy' if dataset == 'kubric' else '.npz'
            for number in range(total):
                (root / (str(number) + suffix)).touch()
            names = sorted(
                (p.name for p in root.iterdir()),
                key=lambda name: hashlib.sha256(f'{dataset}/{name}'.encode()).hexdigest(),
            )
            nc, nh = (3, 6) if dataset == 'kubric' else (1, 2)
            previous[dataset] = dict(
                calibration=names[:nc],
                heldout=names[nc : nc + nh],
                million=names[nc + nh : nc + nh + 512] if dataset == 'kubric' else [],
            )
            (root / 'tmp').mkdir()
            (root / 'tmp' / ('duplicate' + suffix)).touch()
        prior = self.root / 'prior'
        prior.mkdir()
        (prior / 'selection-frozen.json').write_text(json.dumps(dict(datasets=previous)))
        return roots, prior, previous

    def test_new_names_exclude_every_previous_partition_and_nested_duplicates(self):
        roots, prior, previous = self._selection_inputs()
        selected = datasets.build_selection(prior, roots)
        for dataset, selection in selected['datasets'].items():
            excluded = set(
                sum((previous[dataset][key] for key in ('calibration', 'heldout', 'million')), [])
            )
            self.assertFalse(excluded & set(selection['heldout']))
            self.assertEqual(selection['calibration'], previous[dataset]['calibration'])
            self.assertEqual(len(selection['heldout']), 6 if dataset == 'kubric' else 2)
            self.assertEqual(selection['inventory_count'], 527 if dataset == 'kubric' else 5)

    def test_selection_cannot_silently_change_after_freeze(self):
        roots, prior, _ = self._selection_inputs()
        target = self.root / 'prepared'
        first = datasets.freeze_selection(target, prior, roots)
        self.assertEqual(first, datasets.freeze_selection(target, prior, roots))
        (roots['kubric'] / 'additional.npy').touch()
        with self.assertRaisesRegex(ValueError, 'already frozen|inventory/selection'):
            datasets.freeze_selection(target, prior, roots)

    def test_prepared_byte_identity_is_checked_before_reading(self):
        case = datasets.Case(
            'example',
            np.zeros((2, 3, 2), np.float32),
            np.arange(3, dtype=np.float64),
            np.array([[1, 0, 1], [0, 0, 0]], bool),
            'pixels',
            (0.1, 0.5, 1.0),
            'kubric',
            'calibration',
            {},
        )
        path = self.root / 'calibration/example.npz'
        datasets.original.save_case(case, path)
        record = dict(
            split='calibration',
            prepared_file='calibration/example.npz',
            prepared_sha256=datasets.original.sha256_file(path),
        )
        (self.root / 'manifest.json').write_text(json.dumps(dict(cases=[record])))
        restored = next(datasets.load_cases(self.root, 'calibration'))
        np.testing.assert_array_equal(restored.valid, case.valid)
        path.write_bytes(path.read_bytes() + b'tamper')
        with self.assertRaisesRegex(ValueError, 'Prepared source bytes changed'):
            next(datasets.load_cases(self.root, 'calibration'))

    def test_fifteen_synthetics_include_coherence_and_adversarial_masks(self):
        first = list(datasets.synthetic_cases())
        second = list(datasets.synthetic_cases())
        self.assertEqual(len(first), 15)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a.X, b.X)
            self.assertEqual(a.X.shape, (128, 96, 3))
            self.assertTrue(np.all(np.diff(a.times) > 0))
        cases = {c.name: c for c in first}
        self.assertIn('synthetic-affine_field', cases)
        self.assertIn('synthetic-independent_oscillations', cases)
        gaps = cases['synthetic-object_crossings_gaps']
        self.assertFalse(gaps.valid[0].any())
        self.assertEqual(gaps.valid[1].sum(), 1)

    def _freeze_inputs(self):
        manifest = self.root / 'manifest.json'
        options = self.root / 'options.json'
        config = self.root / 'frozen.json'
        manifest.write_text(json.dumps(dict(selection_frozen_sha256='selection')))
        options.write_text('{}\n')
        frozen = dict(
            status='frozen',
            calibration_only=True,
            selection_frozen_sha256='selection',
            methods=['delta', 'spatial-anchors'],
            options_sha256=hashlib.sha256(options.read_bytes()).hexdigest(),
        )
        config.write_text(json.dumps(frozen))
        return manifest, options, config, frozen

    def test_holdout_gate_checks_calibration_selection_methods_and_options(self):
        manifest, options, config, frozen = self._freeze_inputs()
        self.assertEqual(validate_freeze(config, manifest, options, ['delta']), frozen)
        with self.assertRaisesRegex(ValueError, 'requires --frozen-config'):
            validate_freeze(None, manifest, options, ['delta'])
        with self.assertRaisesRegex(ValueError, 'not included'):
            validate_freeze(config, manifest, options, ['unfrozen-method'])
        options.write_text('{"delta":{}}')
        with self.assertRaisesRegex(ValueError, 'options differ'):
            validate_freeze(config, manifest, options, ['delta'])

    def test_gate_rejects_wrong_selection_or_non_calibration_freeze(self):
        manifest, options, config, frozen = self._freeze_inputs()
        frozen['selection_frozen_sha256'] = 'other'
        config.write_text(json.dumps(frozen))
        with self.assertRaisesRegex(ValueError, 'different new holdout'):
            validate_freeze(config, manifest, options, ['delta'])
        frozen['selection_frozen_sha256'] = 'selection'
        frozen['calibration_only'] = False
        config.write_text(json.dumps(frozen))
        with self.assertRaisesRegex(ValueError, 'calibration-only'):
            validate_freeze(config, manifest, options, ['delta'])


if __name__ == '__main__':
    unittest.main()

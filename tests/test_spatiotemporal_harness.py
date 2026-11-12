import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.spatiotemporal.harness import (
    METHODS,
    TARGET,
    freeze_config,
    genuine_shared,
    qualifies_gain,
    validate,
)


class AcceptanceHarnessContracts(unittest.TestCase):
    def test_exact_ten_percent_boundary_requires_real_shared_mode(self):
        shared = dict(
            method='spatial-anchors',
            selected_method='spatial-anchors',
            spatial_stats={'anchor_curves': 1},
        )
        gain = dict(encoded_bytes=900, old_five_oracle_bytes=1000)
        self.assertEqual(qualifies_gain(gain, [shared]), (1, True))
        gain['encoded_bytes'] = 901
        self.assertEqual(qualifies_gain(gain, [shared]), (1, False))
        gain['encoded_bytes'] = 900
        seed = dict(
            method='spatial-anchors',
            selected_method='spatial-anchors',
            spatial_stats={'anchor_curves': 0},
        )
        self.assertEqual(qualifies_gain(gain, [seed]), (0, False))

    def test_auto_label_cannot_fake_sharing_when_packet_is_old_predictor(self):
        row = dict(
            method='auto-spatiotemporal',
            selected_method='delta',
            spatial_stats={'shared_basis_curves': 10},
        )
        self.assertFalse(genuine_shared(row))
        row['selected_method'] = 'spatial-basis'
        self.assertTrue(genuine_shared(row))
        self.assertFalse(
            genuine_shared(dict(method='affine-field', spatial_stats={'selected': {'seed': 2}}))
        )
        self.assertTrue(
            genuine_shared(
                dict(method='affine-field', spatial_stats={'selected': {'translation': 1}})
            )
        )

    def test_freeze_binds_options_and_missing_reports_cannot_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            selection = root / 'selection-frozen.json'
            selection.write_text('{}\n')
            manifest = root / 'manifest.json'
            manifest.write_text(
                json.dumps(
                    dict(
                        selection_frozen_sha256=hashlib.sha256(selection.read_bytes()).hexdigest(),
                        source_hash_disjointness=dict(
                            new_holdout_unique=True,
                            new_holdout_vs_prior_quality=True,
                            new_holdout_vs_prior_million=True,
                        ),
                        cases=[],
                        million_scale=dict(sources=[]),
                    )
                )
            )
            options = root / 'options.json'
            options.write_text('{}\n')
            frozen = root / 'frozen.json'
            scale = root / 'scale.json'
            first = freeze_config(frozen, options, manifest, METHODS)
            self.assertEqual(first['acceptance'], TARGET)
            self.assertEqual(first, freeze_config(frozen, options, manifest, METHODS))
            freeze_config(scale, options, manifest, ['delta', 'spatial-anchors'], profile='scale')
            result = validate(
                {}, manifest, options, frozen, options, scale, root / 'acceptance.json'
            )
            self.assertFalse(result['passed'])
            self.assertTrue(any('Missing completed reports' in x for x in result['problems']))
            options.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'options differ'):
                freeze_config(frozen, options, manifest, METHODS)


if __name__ == '__main__':
    unittest.main()

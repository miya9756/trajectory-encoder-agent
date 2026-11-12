"""Small independent source-format tests; no codec or author process is used."""

import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest

from benchmarks import dt4d_data as data


def fixture(folder):
    rows = []
    # Names deliberately exercise source-case lexical ordering and six strata.
    names = [
        ('animals', 'elephantLN0_act1', 'elephant'),
        ('animals', 'foxXAT_Lie', 'fox'),
        ('animals', 'zebraBM_eat', 'zebra'),
        ('humanoids', 'AJ_Snatch', 'AJ'),
        ('humanoids', 'TY_OneHandClubCombo', 'TY'),
        ('humanoids', 'arissa_Standing1HMagicAttack03', 'arissa'),
    ]
    for group, name, stratum in names:
        path = folder / (name + '.anime')
        base = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        content = struct.pack('<iii9f3i', 60, 3, 1, *base, 0, 1, 2)
        # Offsets are relative to base; accumulating them would quickly differ.
        content += b''.join(
            struct.pack('<9f', *([frame / 100, 0.0, 0.0] * 3)) for frame in range(1, 60)
        )
        path.write_bytes(content)
        rows.append(
            dict(
                group=group,
                id=name,
                path=str(path),
                frames=60,
                vertices=3,
                triangles=1,
                source_bytes=len(content),
                exact_size=True,
                stratum=stratum,
                source_sha256=data.runtime.sha(path),
            )
        )
    inventory = folder / 'inventory.json'
    inventory.write_text(
        json.dumps(
            {
                'records': [
                    {k: v for k, v in row.items() if k not in ('stratum', 'source_sha256')}
                    for row in rows
                ]
            }
        )
    )
    plan = dict(
        status='frozen-before-geometry-decoding',
        selected=rows,
        dataset={'name': 'DeformingThings4D'},
        header_inventory=dict(path=str(inventory), sha256=data.runtime.sha(inventory), records=6),
        recipe=dict(
            eligibility=dict(
                min_frames=60,
                max_frames=240,
                max_vertices=8192,
                max_triangles=16384,
                max_vertex_frames=1048576,
            ),
            animal_species_from_prefix={
                'elephantLN0': 'elephant',
                'foxXAT': 'fox',
                'zebraBM': 'zebra',
            },
        ),
    )
    path = folder / 'plan.json'
    path.write_text(json.dumps(plan))
    return path, plan


class CompleteAnimePreparation(unittest.TestCase):
    def test_all_source_observations_and_exact_frame_clock_are_preserved(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, plan = fixture(root)
            result = data.prepare(path, root / 'prepared', expected_sha256=data.runtime.sha(path))
            self.assertEqual(len(result['samples']), 6)
            for sample, source in zip(result['samples'], plan['selected']):
                raw = Path(source['path']).read_bytes()
                base = np.frombuffer(raw, dtype='<f4', count=9, offset=12).reshape(3, 3)
                offsets = np.frombuffer(raw, dtype='<f4', offset=12 + 9 * 4 + 3 * 4).reshape(
                    59, 3, 3
                )
                original = np.concatenate(
                    (base[None], (base[None] + offsets).astype(np.float32)), axis=0
                )
                actual = np.load(sample['positions_path'], allow_pickle=False)
                np.testing.assert_array_equal(actual.transpose(1, 0, 2), original)
                np.testing.assert_array_equal(
                    np.load(sample['times_path']), np.arange(60, dtype=np.float64)
                )
                np.testing.assert_array_equal(
                    np.load(sample['triangles_path']), np.array([[0, 1, 2]], dtype=np.uint32)
                )
            self.assertEqual(data.prepare_samples(result), result['samples'])

    def test_changed_plan_inventory_or_original_bytes_are_rejected_before_decode(self):
        for which in ('plan', 'inventory', 'source'):
            with self.subTest(which=which), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                path, plan = fixture(root)
                digest = data.runtime.sha(path)
                target = (
                    path
                    if which == 'plan'
                    else Path(
                        plan['header_inventory']['path']
                        if which == 'inventory'
                        else plan['selected'][0]['path']
                    )
                )
                target.write_bytes(target.read_bytes() + b' ')
                with self.assertRaises(ValueError):
                    data.validate_plan(path, digest)

    def test_recipe_cannot_swap_fields_or_silently_drop_observations(self):
        with tempfile.TemporaryDirectory() as temp:
            path, plan = fixture(Path(temp))
            plan['selected'][0], plan['selected'][1] = plan['selected'][1], plan['selected'][0]
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, 'lexical recipe'):
                data.validate_plan(path, data.runtime.sha(path))

    def test_recognizable_but_wrong_clock_is_rejected_even_with_updated_file_hash(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = fixture(root)
            result = data.prepare(path, root / 'prepared', expected_sha256=data.runtime.sha(path))
            row = copy.deepcopy(result['samples'][0])
            np.save(row['times_path'], np.arange(60, dtype=np.float64) / 30)
            row['prepared_files']['times.npy']['sha256'] = data.runtime.sha(row['times_path'])
            with self.assertRaisesRegex(ValueError, 'frame-index clock'):
                data.validate_prepared_sample(row)


if __name__ == '__main__':
    unittest.main()

"""Build the paper's figures and tables from recorded points.

Sizes and errors come from ``docs/benchmarks/unified-current/points.csv``.
Times come from ``paper/data/timing_points.csv``, the point file of one rerun
of the same study (``stage5-v1``, protocol manifest ``aa26587f...``, one core
of an Intel i9-14900K with Turbo Boost off), which timed every series; the
published file has encode times for only two. The script checks that the two
files agree on every archive size. It runs no encoder and loads no source
field. Outputs go to ``paper/generated``.

``paper/data/basis_sweep.csv`` is a separate measurement (``sweep-v1``,
written by ``benchmarks/basis_sweep.py``): the mesh selector with its four
published members and again with the integer linear base as a fifth, per field
and tolerance. It is not part of the published study; the script checks its
four-member sizes against the study's selector points.

``paper/data/basis_holdout.csv`` is the same comparison on nineteen further
DeformingThings4D fields (``heldout-v1``) that were selected by the recipe in
``basis_holdout_plan.json`` from names and headers, before their geometry was
read, and run with the member's settings unchanged.

``paper/data/rig_sweep.csv`` (``rig-member-nov15``) is the five-member selector
with and without a fitted integer rig as a sixth member, at four bone counts,
on the twelve mesh fields and on 24 vertex ranges of the ten AMA sequences.
Cells marked ``rerun`` hit the wall limit when twenty jobs shared the machine
and were repeated from the same source on a pinned core; one cell timed out
again and has no size. ``paper/data/rig_holdout.csv`` is the same comparison on
the nineteen held-out fields, run once under ``rig_holdout_plan.json``, which
was written before any rig code touched them. The script checks that the
selector without the rig reproduces the five-member sizes of the two files
above byte for byte.

The selectors of the published study had four mesh members and ten point-field
members. The paper reports the shipped ones and, as the earlier selector, the
ones before them, with six and twelve members whose bases are followed by MDZ.
``paper/data/selector6_points.csv`` and ``selector6_cases.csv`` are the point
file and the per-case winners of a rerun of the driver's selector series with
the six mesh members and the ten point-field members (``selector6-v1``);
``selector12_points.csv`` and ``selector12_cases.csv`` are a second rerun with
six and twelve (``selector12-v1``); ``bases_points.csv`` is a run of the two
added mesh compositions as fixed series (``bases-v1``). All ran under the
driver and limits of the study. The script checks that the first reproduces
the published GrowFields selector byte for byte and is never larger than the
four-member selector on meshes, and that the second reproduces the first on
meshes byte for byte, winner for winner, and is never larger on GrowFields.

``selector_sparse_points.csv`` and ``selector_sparse_cases.csv`` are a third
rerun of the selector series (``selector-sparse-v1``) with the first sparse
selectors: no profile and no program named, six sparse pipelines for a mesh
and seven point-field rows, the linear base at ranks 16, 32 and 64.
``sparse_points.csv`` is a run of two of those pipelines as fixed series
(``sparse-v1``), and ``sparse_corrections.csv`` counts, in every archive of
the third rerun, the samples that carry a correction.

``selector_spectrum_points.csv`` and ``selector_spectrum_cases.csv`` are the
fourth rerun (``selector-spectrum-v1``, commit 1fab40f) with the selectors as
shipped: four rows each, the linear base at the rank its spectrum asks for.
``spectrum_points.csv`` is that row alone on the twelve meshes, and
``spectrum_corrections.csv`` counts the corrected samples and lists the
computed ranks in every archive of the fourth rerun. The selector's points in
the paper are the fourth rerun; the third stays as the series
``selector-fixed`` and the second as ``selector-mdz``. All other series keep
their published points.

``paper/data/sparse_*`` (other than the three files above) hold the sparse
residual stage on the fields outside the study: nineteen held-out characters,
sixteen ranges of the classic meshes, the tiled point fields and whole tiled
meshes, each run under one of the three ``sparse_plan*.json``.

``paper/data/further_*`` hold three sources that were fetched after the system
was complete and run once under ``further_plan.json`` (``newdata-nov15``): the
foreground Gaussian centres of five Dynamic 3D Gaussians scenes and the first
four Water-3D test trajectories through the tiled point-field selector with ten
and with twelve members, and five Sumner and Popovic mesh animations, cut into
vertex ranges, through the mesh selector with four, five and six members.
``further_tiles_dev.csv`` and the ``dyn3dgs-dev`` rows are the development
scene on which the two added point-field members were chosen.

    python paper/make_assets.py
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

ROOT = Path(__file__).resolve().parents[1]
POINTS = ROOT / 'docs' / 'benchmarks' / 'unified-current' / 'points.csv'
TIMING = Path(__file__).resolve().parent / 'data' / 'timing_points.csv'
TIMING_SHA256 = '80e1c75f7dd22a1dbe8b92d1786d13160f576bc6335698c5df01eb3216f58758'
BASIS = Path(__file__).resolve().parent / 'data' / 'basis_sweep.csv'
BASIS_SHA256 = '6bee13d24d6a102ab959ce9572d455dab97da3a3aa904bbd21b3dcb690d199c5'
HOLDOUT = Path(__file__).resolve().parent / 'data' / 'basis_holdout.csv'
HOLDOUT_SHA256 = '55ccb6c0c652e566e84f149f95782a35a34ce99c3b0358e37f39fcf724aacb59'
HOLDOUT_PLAN = Path(__file__).resolve().parent / 'data' / 'basis_holdout_plan.json'
HOLDOUT_PLAN_SHA256 = 'c34d405784cdd9f641fe218d4593e97768ee531d98b16b2c20987e895fecf410'
SIX = Path(__file__).resolve().parent / 'data' / 'selector6_points.csv'
SIX_SHA256 = '61050c18e771e3606f7cb6745947ec83754f07bbbd62404b7c11d83f7d4e3030'
SIX_CASES = Path(__file__).resolve().parent / 'data' / 'selector6_cases.csv'
SIX_CASES_SHA256 = '15eaead9bc30d288e6741a3eacc8e34a5555dec7ac6d3483c4b60c90c72c8965'
TWELVE = Path(__file__).resolve().parent / 'data' / 'selector12_points.csv'
TWELVE_SHA256 = '194d3ec05498dc0368985e2c6b5b91cd726c3d19eacc0613e440069be6d0c20f'
TWELVE_CASES = Path(__file__).resolve().parent / 'data' / 'selector12_cases.csv'
TWELVE_CASES_SHA256 = '581453217dc060b6a45f82e429967b162a5f58d877eefd23e80dbb6e95535805'
BASES = Path(__file__).resolve().parent / 'data' / 'bases_points.csv'
BASES_SHA256 = '403f706ac7f539d2cb2c2d2c39724533e47ac3cc06881d7e648f8e5bd3f337fd'
# The third rerun: the first sparse selectors, with ranks 16, 32 and 64
# (``selector-sparse-v1``), and two of their pipelines as fixed series (``sparse-v1``).
THIRD = Path(__file__).resolve().parent / 'data' / 'selector_sparse_points.csv'
THIRD_SHA256 = '2c2d4829d86908ed79ee3b633c16ec1f69202610dbb8dbf24f052a08633e3a76'
THIRD_CASES = Path(__file__).resolve().parent / 'data' / 'selector_sparse_cases.csv'
THIRD_CASES_SHA256 = '36a15fda0ba1d7286c22e5459c6335f404d9758f18dbf0b18dbd723f7adff7c0'
SPARSE = Path(__file__).resolve().parent / 'data' / 'sparse_points.csv'
SPARSE_POINTS_SHA256 = 'a4c715241ff0b9e8cc0b491a0f6ec3251d788e8cdf45027c14c5096fe2433c88'
# Per archive of that selector run: how many samples carry a correction.
THIRD_CORRECTIONS = Path(__file__).resolve().parent / 'data' / 'sparse_corrections.csv'
THIRD_CORRECTIONS_SHA256 = '31a3ae7f624c3cf96d260fe8f3c9e9011c635c3500e9ab3d95d2b914e2212f7e'
# The fourth rerun: the shipped default selectors, whose linear base has a
# computed rank (``selector-spectrum-v1``), that row alone on the meshes, and
# per archive the corrected samples and the ranks.
NOW = Path(__file__).resolve().parent / 'data' / 'selector_spectrum_points.csv'
NOW_SHA256 = 'b5f84498cfc1ea6271d3f25c0b84409de96406600c216d709fb45d84dd1c25b7'
NOW_CASES = Path(__file__).resolve().parent / 'data' / 'selector_spectrum_cases.csv'
NOW_CASES_SHA256 = '0258165b445e71d09476329c6805273a464f22f5f3793396b60efe63f5104022'
ALONE = Path(__file__).resolve().parent / 'data' / 'spectrum_points.csv'
ALONE_SHA256 = 'b4926f9988dd7d838d5253a261407e9db2d40b742ab258074ba1f91eb1000475'
CORRECTIONS = Path(__file__).resolve().parent / 'data' / 'spectrum_corrections.csv'
CORRECTIONS_SHA256 = '74cac88dd13fdf69209f3b8d01b54ef39820db5ec7007e284e960a70e18a2ad4'
COARSE = ('0.002', '0.005', '0.01', '0.02', '0.05', '0.1', '0.2', '0.5')
RIG = Path(__file__).resolve().parent / 'data' / 'rig_sweep.csv'
RIG_SHA256 = '09ec82d68ee22015e59e956cab65576e6cc4b44dff89354810087af1de04d19d'
RIG_HOLDOUT = Path(__file__).resolve().parent / 'data' / 'rig_holdout.csv'
RIG_HOLDOUT_SHA256 = '24d3da4b2bd686efb9b2d62d4e7bd5a867189282c10916fd0e1dcaf8f787b9ac'
RIG_PLAN = Path(__file__).resolve().parent / 'data' / 'rig_holdout_plan.json'
RIG_PLAN_SHA256 = '36eb4e6c95d0e7e7f9b99ab58306c30f0233e9ceba775f9ae8e53d6f8267f33d'
RIG_PROFILE = 'rig64-basis64'
DATA = Path(__file__).resolve().parent / 'data'
# Three further sources, run once under ``further_plan.json`` (see the module text).
FURTHER_SHA256 = {
    'further_plan.json': '63f0bd83dc10b292598d280958d255448c1662f57a6c03a895f47445746277de',
    'further_plan_amendment_1.json': '57c12061b711d3cf8f0b202e6ac97400200d5c970f2d1b623e57d7a55d4347a5',
    'further_plan_amendment_2.json': '5dc55c00cb0b7db4a5145ed1d9d9ab02d409cd5186bfcd4a703610417ec83a56',
    'further_gaussian_inputs.json': '620ff40a4b419e11e46c12fc42b1ecf4c2e519aa930430984f41bdeed34fab31',
    'further_tiled.csv': '07d9dd986dbe813c720f31e1f774f05e0702e7074d3f020ee5295e4d1ac261fc',
    'further_tiles_dev.csv': '1f3938ba816e0beba119d2be53510a89fc65bb71656c33c22865782862a28bc9',
    'further_meshes.csv': '9dfd6cb0d01b5c997db82fdf49770d15c88379ae2a914b7cc089a3d20ae28a8d',
    'further_meshes_meta.json': 'a476ea99ded5250762de05e2cd0cb0ad6bd00b4502a8421a0f5baa26d6337d45',
    'further_particles_meta.json': '5224c7cc98224f406f2f6574ea4a4ffeceb61eac6472e3c79dcd10cad509541c',
}
FURTHER_RATIOS = (1e-4, 5e-4, 1e-3, 1e-2)
# The sparse residual stage on the fields outside the thirteen-field study:
# the shipped defaults under ``sparse_plan.json`` (``adopt-nov16``), and the
# profiles that keep the author rows, from the runs the two other plans describe.
SPARSE_SHA256 = {
    'sparse_plan.json': '03a5de7bc35401de939b1777819d42cd8db99b75ee6b3103ecad5a1edf1694c3',
    'sparse_plan_final2.json': '676830178c04aa8601ebd1a39438126ce05ef57b6492d7732d5f312bd159edd6',
    'sparse_plan_final3.json': 'e3f4b9dbc11a2d83df1e0c0fcdb0e6393e7062b57fb319103ffd63a9f34610db',
    'sparse_meshes.csv': '1e2a30aa93664eff2f1e91ef864615a207b14b4e6d57f7d61954d7ce15baa813',
    'sparse_tiled.csv': 'f8b0f18e8e3bab052bb1d7e220ae0a9cba611251fa2cf6a82009b4e57d250414',
    'sparse_tiled_meshes.csv': '875c70c8be650554613d917aa5a794b0204554f9b7fe2ce505e3cff0772fc074',
}
# The rank of the linear base from its spectrum (``spectrum-nov16``): the pilot of
# the estimate, and the lists that use it on the fields outside the study.
SPECTRUM_SHA256 = {
    'spectrum_plan.json': '7333c0f5c210c3cd93a4851594f56ae280e65f735bba48fcbd5560617a004099',
    'spectrum_study_plan.json': 'f3dd0263fe322eb5ca06c95969d23ef89f9b4a02905539221c0417e8432a3bff',
    'spectrum_pilot_estimate.py': '4d4776e21eb1dcafbd42946d3ac03593c02f92d7a5f15fc3fc468cca1194fef4',
    'spectrum_pilot_ranks.csv': 'fcb2188211de5348f53204dcfeffe7f2b0074c2f9483653e636a2e498fac2924',
    'spectrum_pilot_heldout.csv': '500c240c92c34ee93b2f297e061f15387cdb06b1b3566f0a9e602d49a64cf620',
    'spectrum_meshes.csv': '565852ceba7a075a6387820e65e47342c05956b01d46c1d285b3062497157101',
    'spectrum_tiled.csv': '5a994a832260166a3cfe018ac0f2624cdaa28a442d6973b16ca62117e0fa60f0',
    'spectrum_tiled_meshes.csv': '81bbc32019eb15748d13b8d0b8af67a94e7b29c5fbcba4a805927c95ad0f7076',
}
# The held-out character on which the prediction from triangle neighbours was designed.
SPARSE_DESIGN_FIELD = 'ironman_BboyPoseToIdle'
POINT_BASES = ('mdz-basis', 'mdz-morton-basis')
SCENE = {
    'tennis': 'tennis (development)',
    'test-00': 'trajectory 0',
    'test-01': 'trajectory 1',
    'test-02': 'trajectory 2',
    'test-03': 'trajectory 3',
}
SEQUENCE = {
    'horse-gallop': 'horse, gallop',
    'horse-collapse': 'horse, collapse',
    'camel-gallop': 'camel, gallop',
    'camel-collapse': 'camel, collapse',
    'elephant-gallop': 'elephant, gallop',
}
HOLDOUT_GROUPS = ('dt4d-new-subject', 'dt4d-known-rig-new-motion')
OUT = Path(__file__).resolve().parent / 'generated'
MEMBER = {
    'MDZ': 'MDZ',
    'ordering': 'Morton',
    'model': 'lattice',
    'combined': 'Morton + lattice',
    'basis': 'linear base',
    'rig': 'rig + linear base',
}
FIELD = {
    'garment_anim_all__sim_00023': 'garment 23',
    'garment_anim_all__sim_00022': 'garment 22',
    'grasp_all_case1__sim_00437': 'grasp 437',
    'grasp_all_case1__sim_00855': 'grasp 855',
    'collision_all_static_1k__sim_00759': 'collision 759',
    'collision_all_static_1k__sim_00204': 'collision 204',
    'elephantLN0_act1': 'elephant',
    'foxXAT_Lie': 'fox',
    'zebraBM_eat': 'zebra',
    'AJ_Snatch': 'AJ, snatch',
    'TY_OneHandClubCombo': 'TY, club combo',
    'arissa_Standing1HMagicAttack03': 'Arissa, attack',
}

DATASETS = (('growfields', 'GrowFields'), ('cloth', 'Cloth'), ('dt4d', 'DeformingThings4D'))
STRICT = {
    'growfields': ('0.125', '0.25', '0.5', '1.0', '2.0'),
    'cloth': ('0.0001', '0.0002', '0.0005', '0.00075', '0.001'),
    'dt4d': ('0.0001', '0.0002', '0.0005', '0.00075', '0.001'),
}
# series -> (label, colour, marker)
STYLE = {
    'selector': ('Selector (ours)', '#0b5fa5', '*'),
    'selector-fixed': ('Selector, ranks 16, 32, 64', '#3f8fd0', '*'),
    'selector-mdz': ('Earlier selector (MDZ pipelines)', '#7fb2dd', '*'),
    'sparse-spectrum': ('Sparse + linear base', '#de4968', 'h'),
    'sparse-rig': ('Sparse + rig + linear base (64)', '#3b0f70', 'H'),
    'sparse-basis': ('Sparse + linear base (64)', '#8c2981', 'h'),
    'mdz': ('MDZ', '#1a9850', 'o'),
    'mdz-morton': ('MDZ + Morton', '#66bd63', 's'),
    'mdz-lattice': ('MDZ + lattice', '#a6d96a', 'D'),
    'mdz-combined': ('MDZ + Morton + lattice', '#4d9221', 'P'),
    'mdz-basis': ('MDZ + linear base', '#b2182b', 'h'),
    'mdz-rig': ('MDZ + rig + linear base', '#67001f', 'H'),
    'native-temporal': ('Native temporal', '#2a9d8f', 'P'),
    'native-bitplanes': ('Native temporal, bit planes', '#2a9d8f', 'P'),
    'native-auto': ('Native automatic', '#8ab6b0', 'X'),
    'hrtc': ('HRTC', '#d6336c', 'D'),
    'pfpl': ('PFPL', '#c59a1a', 'v'),
    'sperr': ('SPERR', '#5b5ea6', '^'),
    'sperr-lattice': ('SPERR + lattice', '#9a9cd0', '^'),
    'mixpiece': ('Mix-Piece', '#8c5a4a', '>'),
    'hevc8-gray': ('8-bit grid + HEVC (gray)', '#e07b00', 'x'),
    'hevc8-rgb': ('8-bit grid + HEVC (RGB)', '#8046b0', 'x'),
    'hevc12-lossless': ('12-bit grid + lossless HEVC', '#52616b', 'd'),
    'hevc-byteplanes-v4': ('Byte planes + lossless HEVC', '#1f2d3d', '^'),
}
# The main-text figures: the selector and each baseline run on its own.
MAIN = ('selector', 'selector-mdz', 'mdz', 'hrtc', 'sperr', 'pfpl', 'mixpiece', 'hevc8-gray')
TABLE_ORDER = (
    'selector',
    'sparse-spectrum',
    'selector-fixed',
    'sparse-rig',
    'sparse-basis',
    'selector-mdz',
    'mdz-rig',
    'mdz-basis',
    'mdz-combined',
    'mdz-morton',
    'mdz-lattice',
    'mdz',
    'native-temporal',
    'native-bitplanes',
    'native-auto',
    'hrtc',
    'sperr-lattice',
    'sperr',
    'pfpl',
    'mixpiece',
    'hevc-byteplanes-v4',
)


def load():
    rows = []
    with POINTS.open(newline='') as handle:
        for row in csv.DictReader(handle):
            setting = row['setting']
            if setting.startswith('('):
                kind, value = ast.literal_eval(setting)
                index = STRICT[row['dataset']][value] if kind == 'strict' else None
                row['kind'], row['ceiling'] = kind, index
            elif setting == 'middle':
                row['kind'], row['ceiling'] = 'strict', STRICT[row['dataset']][2]
            elif row['series'].startswith('hevc8') or row['series'] == 'hevc12-lossless':
                row['kind'], row['ceiling'] = 'video', None
            else:
                row['kind'], row['ceiling'] = 'strict', setting
            for key in ('complete_bytes', 'visible_samples'):
                row[key] = int(row[key])
            for key in ('rate_bits_per_observed_XYZ', 'rms_percent_D0', 'max_error_percent_D0'):
                row[key] = float(row[key])
            rows.append(row)
    return rows


def load_rerun(path, digest, count):
    """A point file written by the study driver, in the shape of ``load``."""
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == count
    for row in rows:
        assert row['complete'] == 'True' and row['fields'] == row['passed_fields']
        kind, value = row['setting'].split('-')
        row['kind'] = kind
        row['ceiling'] = STRICT[row['dataset']][int(value)] if kind == 'strict' else None
        row['coarse'] = value if kind == 'coarse' else None
        for key in ('complete_bytes', 'visible_samples'):
            row[key] = int(row[key])
        for key in (
            'rate_bits_per_observed_XYZ',
            'rms_percent_D0',
            'max_error_percent_D0',
            'verified_encode_seconds',
            'sourcefree_decode_seconds',
        ):
            row[key] = float(row[key])
    return rows


def current(rows):
    """The study with the selector's points replaced by the rerun of the shipped selectors.

    The selector of the second rerun, six MDZ pipelines on meshes and twelve
    point-field members, stays as the series ``selector-mdz``.
    """
    six = load_rerun(SIX, SIX_SHA256, 39)
    twelve = load_rerun(TWELVE, TWELVE_SHA256, 39)
    earlier = {(r['dataset'], r['setting']): r for r in six}
    for row in twelve:
        before = earlier[(row['dataset'], row['setting'])]
        if row['dataset'] == 'growfields':
            # The twelve point-field members contain the ten of the earlier rerun.
            assert row['complete_bytes'] <= before['complete_bytes']
        else:
            # The mesh selector is the same six members: reproduced byte for byte.
            assert row['complete_bytes'] == before['complete_bytes']
    bases = load_rerun(BASES, BASES_SHA256, 20)
    assert {r['series'] for r in bases} == {'mdz-basis', 'mdz-rig'}
    for row in six:
        old = [
            r
            for r in series(rows, row['dataset'], 'selector')
            if r['kind'] == row['kind']
            and (
                r['ceiling'] == row['ceiling']
                if row['kind'] == 'strict'
                else COARSE[ast.literal_eval(r['setting'])[1]] == row['coarse']
            )
        ]
        assert len(old) == 1
        if row['dataset'] == 'growfields':
            assert old[0]['complete_bytes'] == row['complete_bytes']
        else:
            assert row['complete_bytes'] <= old[0]['complete_bytes']
    kept = [r for r in rows if r['series'] != 'selector']
    added = twelve + bases
    # The selector holds both compositions, so it cannot be larger than either.
    for row in bases:
        mine = at(added, row['dataset'], 'selector', row['ceiling'])
        assert mine['complete_bytes'] <= row['complete_bytes']
    for row in twelve:
        row['series'] = 'selector-mdz'
    third = load_rerun(THIRD, THIRD_SHA256, 39)
    fixed = load_rerun(SPARSE, SPARSE_POINTS_SHA256, 20)
    assert {r['series'] for r in third} == {'selector'}
    assert {r['series'] for r in fixed} == {'sparse-basis', 'sparse-rig'}
    # Both pipelines were rows of the mesh selector with fixed ranks.
    for row in fixed:
        mine = at(third, row['dataset'], 'selector', row['ceiling'])
        assert mine['complete_bytes'] <= row['complete_bytes']
    now = load_rerun(NOW, NOW_SHA256, 39)
    alone = load_rerun(ALONE, ALONE_SHA256, 10)
    assert {r['series'] for r in now} == {'selector'}
    assert {r['series'] for r in alone} == {'sparse-spectrum'}
    # The computed-rank row is a row of the shipped mesh selector, and on
    # cloth it is the selection at every strict tolerance.
    for row in alone:
        mine = at(now, row['dataset'], 'selector', row['ceiling'])
        assert mine['complete_bytes'] <= row['complete_bytes']
        assert (mine['complete_bytes'] == row['complete_bytes']) == (row['dataset'] == 'cloth')
    # With the rank computed every dataset total shrank at every tolerance but
    # one: the characters at the middle tolerance, 33 bytes (0.006%) larger.
    before = {(r['dataset'], r['setting']): r['complete_bytes'] for r in third}
    grew = [r for r in now if r['complete_bytes'] >= before[(r['dataset'], r['setting'])]]
    assert [(r['dataset'], r['setting']) for r in grew] == [('dt4d', 'strict-2')]
    assert grew[0]['complete_bytes'] - before[('dt4d', 'strict-2')] == 33
    for row in third:
        row['series'] = 'selector-fixed'
    added += third + fixed + now + alone
    rows = kept + added
    assert len(rows) == 329
    # At every strict tolerance the shipped selector's dataset total is the
    # smallest of all series that pass the bound, the 33 bytes above excepted.
    for dataset, _ in DATASETS:
        for ceiling in STRICT[dataset]:
            mine = at(rows, dataset, 'selector', ceiling)['complete_bytes']
            for name in TABLE_ORDER[1:]:
                other = at(rows, dataset, name, ceiling)
                assert (other is None or mine <= other['complete_bytes']) != (
                    (dataset, ceiling, name) == ('dt4d', STRICT['dt4d'][2], 'selector-fixed')
                ), (dataset, ceiling, name)
    return rows, added


def stage_name(label):
    """A readable name for a catalogue label of the shipped selectors."""
    if label in ('native-delta', 'native-temporal'):
        return dict({'native-delta': 'Differences', 'native-temporal': 'Polynomial pieces'})[label]
    parts = label.split('+')
    assert parts[-1] == 'sparse', label
    names = []
    for part in parts[:-1]:
        if part == 'morton':
            names.append('Morton')
        elif part == 'basis':
            names.append('linear base')
        elif part.startswith('basis'):
            names.append('linear base (%s)' % part[5:])
        else:
            assert part.startswith('rig'), label
            names.append('rig (%s)' % part[3:])
    name = ' + '.join(names)
    return name[0].upper() + name[1:]


def load_cases():
    """Per-case winners of the four reruns: the shipped selectors and the three before."""
    assert hashlib.sha256(SIX_CASES.read_bytes()).hexdigest() == SIX_CASES_SHA256
    assert hashlib.sha256(TWELVE_CASES.read_bytes()).hexdigest() == TWELVE_CASES_SHA256
    assert hashlib.sha256(THIRD_CASES.read_bytes()).hexdigest() == THIRD_CASES_SHA256
    assert hashlib.sha256(NOW_CASES.read_bytes()).hexdigest() == NOW_CASES_SHA256
    with SIX_CASES.open(newline='') as handle:
        before = {(r['sample_id'], r['setting']): r for r in csv.DictReader(handle)}
    with TWELVE_CASES.open(newline='') as handle:
        earlier = list(csv.DictReader(handle))
    for row in earlier:
        old = before[(row['sample_id'], row['setting'])]
        if row['dataset'] == 'growfields':
            assert int(row['complete_bytes']) <= int(old['complete_bytes'])
        else:
            assert (row['complete_bytes'], row['selected']) == (
                old['complete_bytes'],
                old['selected'],
            )
    with THIRD_CASES.open(newline='') as handle:
        third = list(csv.DictReader(handle))
    with NOW_CASES.open(newline='') as handle:
        cases = list(csv.DictReader(handle))
    for table in (earlier, third, cases):
        assert len(table) == 169
        assert all(r['encode_status'] == 'pass' and r['decode_status'] == 'pass' for r in table)
        assert {(r['sample_id'], r['setting']) for r in table} == set(before)
    # The selectors with fixed ranks against the MDZ ones: larger on two garments
    # at the tightest tolerance, by less than 1.5%, and smaller everywhere else.
    old = {(r['sample_id'], r['setting']): int(r['complete_bytes']) for r in earlier}
    larger = [r for r in third if int(r['complete_bytes']) >= old[(r['sample_id'], r['setting'])]]
    assert len(larger) == 2
    for row in larger:
        assert (row['dataset'], row['setting']) == ('cloth', 'strict-0')
        assert int(row['complete_bytes']) < 1.015 * old[(row['sample_id'], row['setting'])]
    # The shipped selectors are smaller than the MDZ ones in every case: at most
    # 94% of their size, on one garment at the tightest tolerance.
    shares = [int(r['complete_bytes']) / old[(r['sample_id'], r['setting'])] for r in cases]
    assert 0.93 < max(shares) < 0.94 and min(shares) < 0.14
    # Against fixed ranks: smaller in 146 cases, equal in 18 where a rig row
    # that both lists hold wins, and larger in five, by 0.55% at most.
    fixed = {(r['sample_id'], r['setting']): r for r in third}
    change = [int(r['complete_bytes']) / int(fixed[(r['sample_id'], r['setting'])]['complete_bytes']) for r in cases]
    assert [sum(c < 1 for c in change), sum(c == 1 for c in change), sum(c > 1 for c in change)] == [146, 18, 5]
    assert max(change) < 1.0055 and 0.66 < min(change) < 0.67
    for row, share in zip(cases, change):
        assert (share == 1) <= (row['selected'] == fixed[(row['sample_id'], row['setting'])]['selected'] and 'rig' in row['selected'])
    # Winners: the computed-rank row in 148 of 169, on every garment at every tolerance.
    wins = {}
    for row in cases:
        wins[row['selected']] = wins.get(row['selected'], 0) + 1
    assert wins == {'basis+sparse': 148, 'rig32+basis64+sparse': 18, 'morton+basis+sparse': 3}
    assert all(r['selected'] == 'basis+sparse' for r in cases if r['dataset'] == 'cloth')
    assert len({r['selected'] for r in third}) == 7
    seconds = [sum(float(r['verified_encode_seconds']) for r in table) for table in (earlier, third, cases)]
    assert ['%.0f' % s for s in seconds] == ['2247', '4968', '4152']
    assert '%.0f' % max(float(r['verified_encode_seconds']) for r in cases) == '69'
    return cases, earlier


def choices_table(cases):
    """Which candidate the selector chose, per dataset, strict and coarse."""
    lines = []
    for dataset, title in DATASETS:
        part = [r for r in cases if r['dataset'] == dataset]
        counts = {}
        for row in part:
            entry = counts.setdefault(row['selected'], [0, 0])
            entry[not row['setting'].startswith('strict')] += 1
        if lines:
            lines.append(r'\midrule')
        for index, (key, (strict, coarse)) in enumerate(
            sorted(counts.items(), key=lambda item: -sum(item[1]))
        ):
            lines.append(
                '%s & %s & %d & %d & %d \\\\'
                % (title if index == 0 else '', stage_name(key), strict, coarse, strict + coarse)
            )
    (OUT / 'table_choices.tex').write_text('\n'.join(lines) + '\n')


def corrections_table(cases):
    """Share of samples that carry a correction, and of the bytes they take.

    For the archives of the shipped selectors, and for cloth also for those of
    the selectors with ranks 16, 32 and 64.
    """
    assert hashlib.sha256(CORRECTIONS.read_bytes()).hexdigest() == CORRECTIONS_SHA256
    assert hashlib.sha256(THIRD_CORRECTIONS.read_bytes()).hexdigest() == THIRD_CORRECTIONS_SHA256
    with CORRECTIONS.open(newline='') as handle:
        counted = {r['case_id']: r for r in csv.DictReader(handle)}
    with THIRD_CORRECTIONS.open(newline='') as handle:
        fixed = {r['case_id']: r for r in csv.DictReader(handle)}
    assert len(counted) == len(cases) == len(fixed)
    total, before, ranks = {}, {}, {}
    keys = ('samples', 'corrected_samples', 'complete_bytes', 'correction_bytes')
    for case in cases:
        name = 'selector-%s-%s-%s' % (case['setting'], case['dataset'], case['sample_id'])
        row = counted[name]
        assert row['complete_bytes'] == case['complete_bytes']
        # A computed rank is recorded for every group of a linear-base archive and for no other.
        assert bool(row['ranks']) == (row['base'] == 'basis') == case['selected'].endswith('basis+sparse')
        entry = total.setdefault((case['dataset'], case['setting']), [0, 0, 0, 0])
        other = before.setdefault((case['dataset'], case['setting']), [0, 0, 0, 0])
        for index, key in enumerate(keys):
            entry[index] += int(row[key])
            other[index] += int(fixed[name][key])
        if row['ranks']:
            ranks.setdefault((case['dataset'], case['setting']), []).append(
                [int(r) for r in row['ranks'].split()]
            )
    settings = ['strict-%d' % i for i in range(5)] + ['coarse-' + c for c in ('0.01', '0.1')]
    names = ('1', '2', '5', '7.5', '10', '100', '1000')
    lines = []
    for setting, name in zip(settings, names):
        cells = []
        for table, dataset in ((total, 'cloth'), (before, 'cloth'), (total, 'dt4d')):
            samples, corrected, size, packet = table[(dataset, setting)]
            cells += ['%.1f' % (100 * corrected / samples), '%.0f' % (100 * packet / size)]
        lines.append(name + ' & ' + ' & '.join(cells) + r' \\')
    (OUT / 'table_corrections.tex').write_text('\n'.join(lines) + '\n')
    # The ranks the text quotes: cloth 128 to 384 at the tightest tolerance and
    # 64 to 192 at the middle one, the characters 12 to 96 where the linear row
    # wins, GrowFields 48, 24, 24 for its three groups, and rank 1 on every mesh
    # at the loosest tolerance.
    cloth = [r[0] for r in ranks[('cloth', 'strict-0')]]
    assert (min(cloth), max(cloth)) == (128, 384)
    cloth = [r[0] for r in ranks[('cloth', 'strict-2')]]
    assert (min(cloth), max(cloth)) == (64, 192)
    strict = [r[0] for i in range(5) for r in ranks[('dt4d', 'strict-%d' % i)]]
    assert (min(strict), max(strict)) == (12, 96)
    assert ranks[('growfields', 'strict-0')] == [[48, 24, 24]]
    assert all(r == [1] for d in ('cloth', 'dt4d') for r in ranks[(d, 'coarse-0.5')])
    return total


def series(rows, dataset, name):
    return [r for r in rows if r['dataset'] == dataset and r['series'] == name]


def load_timing(rows):
    """The rerun's points, checked against the published sizes."""
    assert hashlib.sha256(TIMING.read_bytes()).hexdigest() == TIMING_SHA256
    with TIMING.open(newline='') as handle:
        timed = list(csv.DictReader(handle))
    for row in timed:
        row['complete_bytes'] = int(row['complete_bytes'])
        for key in (
            'rate_bits_per_observed_XYZ',
            'verified_encode_seconds',
            'sourcefree_decode_seconds',
        ):
            row[key] = float(row[key])

    def sizes(table):
        return sorted((r['dataset'], r['series'], r['complete_bytes']) for r in table)

    assert sizes(timed) == sizes(rows)
    return timed


def draw(axis, rows, dataset, x_key, keys, handles):
    for key in keys:
        label, colour, marker = STYLE[key]
        points = sorted(series(rows, dataset, key), key=lambda r: r[x_key])
        if not points:
            continue
        if x_key.endswith('_seconds'):
            points.sort(key=lambda r: -r['rate_bits_per_observed_XYZ'])
        ours = key == 'selector'
        cross = marker == 'x'
        (line,) = axis.plot(
            [r[x_key] for r in points],
            [r['rate_bits_per_observed_XYZ'] for r in points],
            color=colour,
            marker=marker,
            markersize=7 if ours else 3.5,
            linewidth=1.8 if ours else 0.8,
            linestyle='-' if len(points) > 1 else 'none',
            markeredgecolor=colour if cross else 'white',
            markeredgewidth=0.9 if cross else 0.4,
            zorder=5 if ours else 2,
        )
        handles.setdefault(label, line)
    axis.set_xscale('log')
    axis.grid(True, linewidth=0.3, alpha=0.5)
    axis.set_ylim(bottom=0)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)


def legend(fig, handles, ncol, bottom):
    fig.legend(
        handles.values(),
        handles.keys(),
        loc='lower center',
        ncol=ncol,
        frameon=False,
        fontsize=6.5,
        columnspacing=1.2,
        handlelength=1.8,
    )
    fig.tight_layout(rect=(0, bottom, 1, 1), w_pad=0.8)


def main_figure(rows):
    """Rate against RMS error: the selector and the standalone baselines."""
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.75))
    handles = {}
    for axis, (dataset, title) in zip(axes, DATASETS):
        draw(axis, rows, dataset, 'rms_percent_D0', MAIN, handles)
        axis.set_title(title, fontsize=8.5)
        axis.set_xlabel('RMS error (% of initial diagonal)')
    axes[0].set_ylabel('bits per observed XYZ')
    legend(fig, handles, 4, 0.15)
    fig.savefig(OUT / 'rd_rms.pdf')
    # The same figure for the README.
    fig.savefig(OUT / 'rd_rms.png', dpi=200)
    plt.close(fig)


def time_figure(timed):
    """Rate against encoding time (top) and decoding time (bottom)."""
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'pdf.fonttype': 42})
    fig, grid = plt.subplots(2, 3, figsize=(7.1, 4.7))
    handles = {}
    panels = (
        ('verified_encode_seconds', 'verified encoding time (s)'),
        ('sourcefree_decode_seconds', 'decoding time (s)'),
    )
    for row, (axes, (x_key, x_label)) in enumerate(zip(grid, panels)):
        for axis, (dataset, title) in zip(axes, DATASETS):
            draw(axis, timed, dataset, x_key, MAIN, handles)
            axis.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            axis.xaxis.set_major_formatter(FormatStrFormatter('%g'))
            axis.xaxis.set_minor_formatter(NullFormatter())
            if row == 0:
                axis.set_title(title, fontsize=8.5)
            axis.set_xlabel(x_label)
        axes[0].set_ylabel('bits per observed XYZ')
    legend(fig, handles, 4, 0.08)
    fig.savefig(OUT / 'rd_time.pdf')
    plt.close(fig)


def figure(rows, x_key, x_label, name):
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.35))
    handles = {}
    for axis, (dataset, title) in zip(axes, DATASETS):
        for key, (label, colour, marker) in STYLE.items():
            points = sorted(series(rows, dataset, key), key=lambda r: r[x_key])
            if not points:
                continue
            ours = key == 'selector'
            cross = marker == 'x'
            (line,) = axis.plot(
                [r[x_key] for r in points],
                [r['rate_bits_per_observed_XYZ'] for r in points],
                color=colour,
                marker=marker,
                markersize=7 if ours else 3.5,
                linewidth=1.8 if ours else 0.8,
                linestyle='-' if len(points) > 1 else 'none',
                markeredgecolor=colour if cross else 'white',
                markeredgewidth=0.9 if cross else 0.4,
                zorder=5 if ours else 2,
            )
            handles.setdefault(label, line)
        axis.set_xscale('log')
        axis.set_title(title, fontsize=8.5)
        axis.set_xlabel(x_label)
        axis.grid(True, linewidth=0.3, alpha=0.5)
        axis.set_ylim(bottom=0)
        for side in ('top', 'right'):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel('bits per observed XYZ')
    fig.legend(
        handles.values(),
        handles.keys(),
        loc='lower center',
        ncol=4,
        frameon=False,
        fontsize=6.5,
        columnspacing=1.2,
        handlelength=1.8,
    )
    fig.tight_layout(rect=(0, 0.25, 1, 1), w_pad=0.8)
    fig.savefig(OUT / (name + '.pdf'))
    plt.close(fig)


def at(rows, dataset, name, ceiling):
    for row in series(rows, dataset, name):
        if row['kind'] == 'strict' and row['ceiling'] == ceiling:
            return row
    return None


def middle_table(rows):
    """Every strict-grid series at the middle ceiling, three datasets side by side."""
    lines = []
    for key in TABLE_ORDER:
        cells = []
        for dataset, _ in DATASETS:
            row = at(rows, dataset, key, STRICT[dataset][2])
            if row is None:
                cells += ['--', '--']
            else:
                cells += [
                    '%.3f' % (row['complete_bytes'] / 1e6),
                    '%.2f' % row['rate_bits_per_observed_XYZ'],
                ]
        label = STYLE[key][0]
        if key == 'selector':
            label = r'\textbf{' + label + '}'
            cells = [r'\textbf{' + c + '}' for c in cells]
        lines.append(label + ' & ' + ' & '.join(cells) + r' \\')
        if key == 'selector':
            lines.append(r'\midrule')
    (OUT / 'table_middle.tex').write_text('\n'.join(lines) + '\n')


def full_table(rows, dataset):
    """Megabytes at each of the five strict ceilings for one dataset."""
    lines = []
    for key in TABLE_ORDER:
        cells = []
        for ceiling in STRICT[dataset]:
            row = at(rows, dataset, key, ceiling)
            cells.append('--' if row is None else '%.3f' % (row['complete_bytes'] / 1e6))
        if all(c == '--' for c in cells):
            continue
        lines.append(STYLE[key][0] + ' & ' + ' & '.join(cells) + r' \\')
    (OUT / ('table_strict_%s.tex' % dataset)).write_text('\n'.join(lines) + '\n')


def coarse_table(rows):
    """The eight coarse settings of the selector and of the selector before it."""
    lines = []
    for dataset, title in DATASETS:
        for name, label in (('selector', title), ('selector-mdz', r'\quad earlier')):
            points = [r for r in series(rows, dataset, name) if r['kind'] == 'coarse']
            points.sort(key=lambda r: COARSE.index(r['coarse']))
            assert len(points) == len(COARSE)
            cells = ['%.2f' % r['rate_bits_per_observed_XYZ'] for r in points]
            lines.append(label + ' & ' + ' & '.join(cells) + r' \\')
    (OUT / 'table_coarse.tex').write_text('\n'.join(lines) + '\n')


def video_table(rows):
    """Eight-bit grid plus HEVC: rate, RMS and worst error per quality setting."""
    lines = []
    for dataset, title in DATASETS:
        points = series(rows, dataset, 'hevc8-gray')
        points.sort(key=lambda r: -1 if r['setting'] == 'L' else int(r['setting']))
        for index, row in enumerate(points):
            name = 'lossless' if row['setting'] == 'L' else 'CRF ' + row['setting']
            lines.append(
                '%s & %s & %.2f & %.3f & %.2f \\\\'
                % (
                    title if index == 0 else '',
                    name,
                    row['rate_bits_per_observed_XYZ'],
                    row['rms_percent_D0'],
                    row['max_error_percent_D0'],
                )
            )
        if dataset != DATASETS[-1][0]:
            lines.append(r'\midrule')
    (OUT / 'table_video.tex').write_text('\n'.join(lines) + '\n')


def load_basis(rows):
    """The fifth-member sweep, checked against the study's selector sizes."""
    assert hashlib.sha256(BASIS.read_bytes()).hexdigest() == BASIS_SHA256
    with BASIS.open(newline='') as handle:
        sweep = list(csv.DictReader(handle))
    for row in sweep:
        for key in ('positions', 'bytes'):
            row[key] = int(row[key])
        for key in ('seconds', 'worst_over_epsilon', 'rms_over_d0'):
            row[key] = float(row[key])
        assert row['worst_over_epsilon'] <= 1
    assert len(sweep) == 12 * 8 * 2
    # DeformingThings4D reproduces the study byte for byte. Two cloth fields
    # got a tolerance one unit in the last place away from the study's (the
    # sweep recomputed D0), which moves the cloth totals by up to 0.05%.
    slack = dict(cloth=5e-4, dt4d=0)
    for dataset, limit in slack.items():
        published = sorted(r['complete_bytes'] for r in series(rows, dataset, 'selector'))
        for point in basis_points(sweep, dataset, 'four'):
            nearest = min(published, key=lambda b: abs(b - point['bytes']))
            assert abs(nearest - point['bytes']) <= limit * nearest, (dataset, point)
    return sweep


def load_holdout(sweep):
    """The same comparison on fields frozen before their geometry was read."""
    assert hashlib.sha256(HOLDOUT.read_bytes()).hexdigest() == HOLDOUT_SHA256
    assert hashlib.sha256(HOLDOUT_PLAN.read_bytes()).hexdigest() == HOLDOUT_PLAN_SHA256
    plan = json.loads(HOLDOUT_PLAN.read_text())
    with HOLDOUT.open(newline='') as handle:
        held = list(csv.DictReader(handle))
    for row in held:
        for key in ('positions', 'bytes'):
            row[key] = int(row[key])
        for key in ('seconds', 'worst_over_epsilon', 'rms_over_d0'):
            row[key] = float(row[key])
        assert row['worst_over_epsilon'] <= 1
    names = {r['sample_id'] for r in held}
    assert names == {r['id'] for r in plan['selected']} and len(held) == len(names) * 16
    assert not names & {r['sample_id'] for r in sweep} and not names & set(plan['excluded_ids'])
    assert [float(r) for r in sorted({r['ratio'] for r in held}, key=float)] == plan['ratios']
    return held


def basis_points(sweep, dataset, members):
    """Dataset totals per tolerance, tightest first."""
    points = []
    group = [r for r in sweep if r['dataset'] == dataset and r['members'] == members]
    for ratio in sorted({r['ratio'] for r in group}, key=float):
        part = [r for r in group if r['ratio'] == ratio]
        count = sum(r['positions'] for r in part)
        size = sum(r['bytes'] for r in part)
        mse = sum(r['positions'] * r['rms_over_d0'] ** 2 for r in part) / count
        points.append(
            dict(
                ratio=ratio,
                bytes=size,
                rate=8 * size / count,
                rms=100 * mse**0.5,
                seconds=sum(r['seconds'] for r in part),
                wins=sum(r['selected'] == 'basis' for r in part),
                fields=len(part),
            )
        )
    return points


def basis_figure(sweep):
    """Rate against RMS error with four and with five selector members."""
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 2.35), sharey=True)
    styles = (
        ('four', 'Selector, four members', STYLE['selector'][1], '*', 6),
        ('five', 'Selector with the linear base', '#c1121f', 'o', 4),
    )
    handles = {}
    for axis, (dataset, title) in zip(axes, DATASETS[1:]):
        for members, label, colour, marker, size in styles:
            points = basis_points(sweep, dataset, members)
            (line,) = axis.plot(
                [p['rms'] for p in points],
                [p['rate'] for p in points],
                color=colour,
                marker=marker,
                markersize=size,
                linewidth=1.3,
                markeredgecolor='white',
                markeredgewidth=0.4,
            )
            handles.setdefault(label, line)
        axis.set_xscale('log')
        axis.set_title(title, fontsize=8.5)
        axis.set_xlabel('RMS error (% of $D_0$)')
        axis.grid(True, linewidth=0.3, alpha=0.5)
        for side in ('top', 'right'):
            axis.spines[side].set_visible(False)
    axes[0].set_ylim(0, 12.5)
    axes[0].set_ylabel('bits per observed XYZ')
    legend(fig, handles, 1, 0.13)
    fig.savefig(OUT / 'rd_basis.pdf')
    plt.close(fig)


def winner_map(sweep, held):
    """Which of the five members wins, per field and tolerance."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'pdf.fonttype': 42})
    members = list(MEMBER)
    colours = ['#1a9850', '#a6d96a', '#fdae61', '#f46d43', '#2b5c9e']
    groups = (
        ('Cloth', [r for r in sweep if r['dataset'] == 'cloth']),
        ('DeformingThings4D', [r for r in sweep if r['dataset'] == 'dt4d']),
        ('Held out: new characters', [r for r in held if r['dataset'] == HOLDOUT_GROUPS[0]]),
        ('Held out: new motions', [r for r in held if r['dataset'] == HOLDOUT_GROUPS[1]]),
    )
    ratios = sorted({r['ratio'] for r in sweep}, key=float)
    labels, grid, breaks = [], [], []
    for title, rows in groups:
        breaks.append((len(grid), title))
        names = list(dict.fromkeys(r['sample_id'] for r in rows))
        for name in [n for n in FIELD if n in names] + [n for n in names if n not in FIELD]:
            chosen = {r['ratio']: r['selected'] for r in rows if r['sample_id'] == name}
            assert len({(r['ratio']) for r in rows if r['sample_id'] == name}) == len(ratios)
            five = {
                r['ratio']: r['selected']
                for r in rows
                if r['sample_id'] == name and r['members'] == 'five'
            }
            assert set(five) == set(chosen)
            grid.append([members.index(five[ratio]) for ratio in ratios])
            labels.append(FIELD.get(name, name.replace('_', ', ', 1)))
    fig, axis = plt.subplots(figsize=(3.4, 0.145 * len(grid) + 1.0))
    axis.imshow(grid, cmap=ListedColormap(colours), vmin=0, vmax=len(members) - 1, aspect='auto')
    axis.set_xticks(range(len(ratios)), ['%g' % (float(r) * 1e4) for r in ratios], fontsize=6)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel(r'tolerance, $10^{4}\,\epsilon/D_0$')
    axis.set_xticks([x - 0.5 for x in range(1, len(ratios))], minor=True)
    axis.set_yticks([y - 0.5 for y in range(1, len(grid))], minor=True)
    axis.grid(which='minor', color='white', linewidth=0.8)
    axis.tick_params(which='both', length=0)
    for row, _ in breaks[1:]:
        axis.axhline(row - 0.5, color='black', linewidth=1.0)
    for side in axis.spines.values():
        side.set_visible(False)
    fig.legend(
        [Patch(color=c) for c in colours],
        ['MDZ', 'MDZ + Morton', 'MDZ + lattice', 'MDZ + Morton + lattice', 'linear base + MDZ'],
        loc='lower center',
        ncol=2,
        frameon=False,
        fontsize=6.5,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(OUT / 'winner_map.pdf')
    fig.savefig(OUT / 'winner_map.png', dpi=220)
    plt.close(fig)


def basis_table(sweep, datasets, name):
    """Rate with four and five members at each tolerance, two groups of fields."""
    lines = []
    both = [
        list(zip(basis_points(sweep, d, 'four'), basis_points(sweep, d, 'five'))) for d in datasets
    ]
    for pairs in zip(*both):
        cells = ['$%g$' % (float(pairs[0][0]['ratio']) * 1e4)]
        for four, five in pairs:
            assert four['ratio'] == five['ratio'] and five['bytes'] <= four['bytes']
            cells += [
                '%.2f' % four['rate'],
                '%.2f' % five['rate'],
                '$%.0f\\%%$' % (100 * five['bytes'] / four['bytes']),
                '%d' % five['wins'],
            ]
        lines.append(' & '.join(cells) + r' \\')
    (OUT / name).write_text('\n'.join(lines) + '\n')


def load_rig(path, digest, baseline, fields, missing):
    """The sixth-member sweep, checked against the five-member sizes."""
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == fields * 8 * 5
    five = {
        (r['sample_id'], float(r['ratio'])): r['bytes'] for r in baseline if r['members'] == 'five'
    }
    without = {}
    for row in rows:
        row['positions'] = int(row['positions'])
        if not row['bytes']:
            assert row['selected'] == 'timeout'
            continue
        row['bytes'] = int(row['bytes'])
        assert float(row['worst_over_epsilon']) <= 1
        key = (row['sample_id'], float(row['ratio']))
        if row['profile'] == 'none':
            without[key] = row['bytes']
            assert five.get(key, row['bytes']) == row['bytes'], key
    assert sum(not r['bytes'] for r in rows) == missing
    assert all(
        r['bytes'] <= without[(r['sample_id'], float(r['ratio']))] for r in rows if r['bytes']
    )
    return rows


def rig_points(rows, dataset, profile):
    """Dataset totals per tolerance, tightest first."""
    points = []
    group = [r for r in rows if r['dataset'] == dataset and r['profile'] == profile]
    for ratio in sorted({r['ratio'] for r in group}, key=float):
        part = [r for r in group if r['ratio'] == ratio]
        count = sum(r['positions'] for r in part)
        size = sum(r['bytes'] for r in part)
        points.append(
            dict(
                ratio=ratio,
                bytes=size,
                rate=8 * size / count,
                wins=sum(r['selected'] == 'rig' for r in part),
            )
        )
    return points


def rig_table(rows, datasets, name, wins):
    """Rate without and with the rig member at each tolerance, per group of fields."""
    lines = []
    both = [
        list(zip(rig_points(rows, d, 'none'), rig_points(rows, d, RIG_PROFILE))) for d in datasets
    ]
    for pairs in zip(*both):
        cells = ['$%g$' % (float(pairs[0][0]['ratio']) * 1e4)]
        for five, six in pairs:
            assert five['ratio'] == six['ratio'] and six['bytes'] <= five['bytes']
            cells += [
                '%.2f' % five['rate'],
                '%.2f' % six['rate'],
                '$%.0f\\%%$' % (100 * six['bytes'] / five['bytes']),
            ] + (['%d' % six['wins']] if wins else [])
        lines.append(' & '.join(cells) + r' \\')
    (OUT / name).write_text('\n'.join(lines) + '\n')


def ablation_table(held, rig_held, sparse, computed):
    """Held-out fields with four, five and six MDZ members and with the default: bits per position.

    The default is the fourth round, with the computed rank; the third round,
    with ranks 16, 32 and 64, is checked against it here and quoted in the text.
    """
    lines = []
    columns = []
    for dataset in HOLDOUT_GROUPS:
        columns += [basis_points(held, dataset, 'four'), basis_points(held, dataset, 'five')]
        columns.append(rig_points(rig_held, dataset, RIG_PROFILE))
        columns.append(sparse_points(computed, dataset))
        for fixed, now in zip(sparse_points(sparse, dataset), columns[-1]):
            # Computing the rank gains at the tight tolerances and loses nowhere.
            assert now['bytes'] <= fixed['bytes'] * 1.0002, (dataset, now['ratio'])
    new = sparse_points(computed, HOLDOUT_GROUPS[0])
    old = sparse_points(sparse, HOLDOUT_GROUPS[0])
    assert ['%.2f' % r['rate'] for r in old[:3]] == ['4.39', '3.30', '2.27']
    assert ['%.2f' % r['rate'] for r in new[:3]] == ['3.64', '2.98', '2.23']
    rest = sparse_points(computed, HOLDOUT_GROUPS[0], skip=(SPARSE_DESIGN_FIELD,))
    assert '%.2f' % rest[2]['rate'] == '2.19'
    six = {
        (r['sample_id'], float(r['ratio'])): r['bytes']
        for r in rig_held
        if r['profile'] == RIG_PROFILE
    }
    shares = [r['bytes'] / six[(r['sample_id'], r['ratio'])] for r in computed if r['dataset'] in HOLDOUT_GROUPS]
    print('held-out, current / six members: %.3f to %.3f over %d' % (min(shares), max(shares), len(shares)))
    for cells in zip(*columns):
        assert len({float(c['ratio']) for c in cells}) == 1
        assert cells[1]['bytes'] >= cells[2]['bytes'] and cells[5]['bytes'] >= cells[6]['bytes']
        # The default is smaller than the six MDZ members at every tolerance.
        assert cells[3]['bytes'] < cells[2]['bytes'] and cells[7]['bytes'] < cells[6]['bytes']
        lines.append(
            ' & '.join(
                ['$%g$' % (float(cells[0]['ratio']) * 1e4)] + ['%.2f' % c['rate'] for c in cells]
            )
            + r' \\'
        )
    (OUT / 'table_ablation.tex').write_text('\n'.join(lines) + '\n')


def load_further():
    """The three further sources: tiled point fields, classic meshes and their plan."""
    for name, digest in FURTHER_SHA256.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    plan = json.loads((DATA / 'further_plan.json').read_text())
    assert plan['status'] == 'frozen-before-any-selector-run-on-these-fields'
    for index in (1, 2):
        note = json.loads((DATA / ('further_plan_amendment_%d.json' % index)).read_text())
        assert note['plan_sha256'] == FURTHER_SHA256['further_plan.json']
    with (DATA / 'further_tiled.csv').open(newline='') as handle:
        tiled = list(csv.DictReader(handle))
    for row in tiled:
        for key in ('tracks', 'frames', 'tiles', 'bytes'):
            row[key] = int(row[key])
        for key in ('ratio', 'seconds', 'worst_over_epsilon', 'max_tile_seconds'):
            row[key] = float(row[key])
        row['winners'] = json.loads(row['winners'])
        assert row['worst_over_epsilon'] <= 1 and sum(row['winners'].values()) == row['tiles']
    assert len(tiled) == 85
    cells = {(r['group'], r['field'], r['ratio'], r['profile']): r for r in tiled}
    for (group, field, ratio, profile), row in cells.items():
        if profile == 'with-bases':
            ten = cells[(group, field, ratio, 'balanced')]
            # The twelve members contain the ten, tile by tile.
            assert row['bytes'] <= ten['bytes'] and row['tiles'] == ten['tiles']
            assert not set(ten['winners']) & set(POINT_BASES)
    with (DATA / 'further_meshes.csv').open(newline='') as handle:
        meshes = list(csv.DictReader(handle))
    for row in meshes:
        for key in ('vertices', 'frames', 'faces', 'bytes'):
            row[key] = int(row[key])
        for key in ('ratio', 'seconds', 'worst_over_epsilon', 'squared_error'):
            row[key] = float(row[key])
        assert row['worst_over_epsilon'] <= 1
    assert len(meshes) == 16 * 8 * 3
    sizes = {(r['part'], r['ratio'], r['members']): r['bytes'] for r in meshes}
    for (part, ratio, members), size in sizes.items():
        if members == 'four':
            assert sizes[(part, ratio, 'six')] <= sizes[(part, ratio, 'five')] <= size
    meta = json.loads((DATA / 'further_meshes_meta.json').read_text())
    for name, row in meta.items():
        parts = {r['part']: r['vertices'] for r in meshes if r['sequence'] == name}
        assert len(parts) == row['parts'] and sum(parts.values()) == row['vertices']
    with (DATA / 'further_tiles_dev.csv').open(newline='') as handle:
        dev = [r for r in csv.DictReader(handle)]
    return tiled, meshes, meta, dev


def load_sparse(held, meshes, tiled):
    """The sparse stage on the held-out meshes, the classic meshes and the tiled fields."""
    for name, digest in SPARSE_SHA256.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    plan = json.loads((DATA / 'sparse_plan.json').read_text())
    assert plan['status'] == 'written before any job of this run started'
    with (DATA / 'sparse_meshes.csv').open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ('positions', 'bytes'):
            row[key] = int(row[key])
        row['ratio'] = float(row['ratio'])
    ratios = sorted({float(r['ratio']) for r in held})
    assert sorted({r['ratio'] for r in rows}) == ratios
    names = {r['sample_id'] for r in held}
    assert {r['sample_id'] for r in rows if r['dataset'] in HOLDOUT_GROUPS} == names
    assert {r['sample_id'] for r in rows if r['dataset'] == 'sumner'} == {r['part'] for r in meshes}
    assert len(rows) == (len(names) + 16) * len(ratios)
    # The rank-64 row alone against the selection with fixed ranks, on the held-out
    # characters at the five strict tolerances: what ``fast`` was before the rank was computed.
    alone, worst = [], 0.0
    for ratio in ratios[:5]:
        pool = [r for r in rows if r['dataset'] in HOLDOUT_GROUPS and r['ratio'] == ratio]
        sizes = [int(r['basis64+sparse']) for r in pool]
        alone.append(sum(sizes) / sum(r['bytes'] for r in pool))
        worst = max(worst, max(size / r['bytes'] for size, r in zip(sizes, pool)))
    assert ratios[4] == 1e-3 and 1.04 < min(alone) and max(alone) < 1.085 and 1.35 < worst < 1.36
    with (DATA / 'sparse_tiled.csv').open(newline='') as handle:
        fields = list(csv.DictReader(handle))
    for row in fields:
        for key in ('tracks', 'frames', 'tiles', 'bytes'):
            row[key] = int(row[key])
        for key in ('ratio', 'seconds', 'worst_over_epsilon', 'max_tile_seconds'):
            row[key] = float(row[key])
        row['winners'] = json.loads(row['winners'])
        assert row['worst_over_epsilon'] <= 1 and sum(row['winners'].values()) == row['tiles']
        before = [
            r
            for r in tiled
            if (r['group'], r['field'], r['ratio'], r['profile'])
            == (row['group'], row['field'], row['ratio'], 'with-bases')
        ]
        assert len(before) == 1 and before[0]['tiles'] == row['tiles']
    assert len(fields) == 2 * 9 * len(FURTHER_RATIOS)
    with (DATA / 'sparse_tiled_meshes.csv').open(newline='') as handle:
        whole = list(csv.DictReader(handle))
    for row in whole:
        for key in ('vertices', 'frames', 'faces', 'tiles', 'bytes', 'topology_bytes'):
            row[key] = int(row[key])
        for key in ('ratio', 'seconds', 'worst_over_epsilon', 'max_tile_seconds'):
            row[key] = float(row[key])
        assert row['worst_over_epsilon'] <= 1
    assert len(whole) == 15 * 2 * len(FURTHER_RATIOS)
    return rows, fields, whole


def sparse_points(rows, dataset, skip=()):
    """Group totals of the staged default per tolerance, tightest first."""
    points = []
    group = [r for r in rows if r['dataset'] == dataset and r['sample_id'] not in skip]
    for ratio in sorted({r['ratio'] for r in group}):
        part = [r for r in group if r['ratio'] == ratio]
        size = sum(r['bytes'] for r in part)
        wins = {}
        for row in part:
            wins[row['selected']] = wins.get(row['selected'], 0) + 1
        points.append(
            dict(
                ratio=ratio,
                bytes=size,
                rate=8 * size / sum(r['positions'] for r in part),
                wins=wins,
                fields=len(part),
                seconds=sum(float(r['seconds']) for r in part),
            )
        )
    return points


def sparse_mesh_pool(rows, meta, ratio, sequence=None):
    """The classic meshes as ``mesh_pool`` counts them, with the staged default."""
    names = [sequence] if sequence else sorted(meta)
    part = [
        r
        for r in rows
        if r['dataset'] == 'sumner'
        and r['ratio'] == ratio
        and r['sample_id'].rsplit('.', 1)[0] in names
    ]
    assert len(part) == sum(meta[n]['parts'] for n in names)
    size = sum(r['bytes'] for r in part) + 12 * sum(meta[n]['cross_triangles'] for n in names)
    slots = sum(meta[n]['vertices'] * meta[n]['frames'] for n in names)
    return dict(bytes=size, rate=8 * size / slots, parts=len(part))


def tiled_pool(tiled, group, profile, ratio, field=None):
    """Sum of the complete archives of a group of tiled fields at one tolerance."""
    rows = [
        r
        for r in tiled
        if r['group'] == group
        and r['profile'] == profile
        and r['ratio'] == ratio
        and field in (None, r['field'])
    ]
    assert rows
    size = sum(r['bytes'] for r in rows)
    slots = sum(r['tracks'] * r['frames'] for r in rows)
    wins = {}
    for row in rows:
        for label, count in row['winners'].items():
            wins[label] = wins.get(label, 0) + count
    return dict(
        bytes=size,
        rate=8 * size / slots,
        seconds=sum(r['seconds'] for r in rows),
        tiles=sum(r['tiles'] for r in rows),
        tracks=sum(r['tracks'] for r in rows),
        fields=len(rows),
        wins=wins,
        base_tiles=sum(wins.get(label, 0) for label in POINT_BASES),
    )


def mesh_pool(meshes, meta, members, ratio, sequence=None):
    """Sum over vertex ranges, with the triangles that cross a range counted raw."""
    names = [sequence] if sequence else sorted(meta)
    rows = [
        r
        for r in meshes
        if r['sequence'] in names and r['members'] == members and r['ratio'] == ratio
    ]
    assert len(rows) == sum(meta[n]['parts'] for n in names)
    size = sum(r['bytes'] for r in rows) + 12 * sum(meta[n]['cross_triangles'] for n in names)
    slots = sum(meta[n]['vertices'] * meta[n]['frames'] for n in names)
    spread = sum(meta[n]['squared_deviation_from_frame_means'] for n in names)
    return dict(
        bytes=size,
        rate=8 * size / slots,
        seconds=sum(r['seconds'] for r in rows),
        parts=len(rows),
        rig=sum(r['selected'] == 'rig' for r in rows),
        base=sum(r['selected'] in ('rig', 'basis') for r in rows),
        kg=100 * (sum(r['squared_error'] for r in rows) / spread) ** 0.5,
    )


def further_table(tiled, meshes, meta, sparse, fields, computed_meshes, computed_tiled):
    """Main text: each further source with the four generations of selector, four tolerances."""
    lines = []
    for title, group in (('Gaussian scenes', 'dyn3dgs'), ('Fluid particles', 'water3d')):
        for index, ratio in enumerate(FURTHER_RATIOS):
            ten = tiled_pool(tiled, group, 'balanced', ratio)
            twelve = tiled_pool(tiled, group, 'with-bases', ratio)
            fixed = tiled_pool(fields, group, 'sparse', ratio)
            now = tiled_pool(computed_tiled, group, 'computed', ratio)
            assert now['tiles'] == fixed['tiles'] == twelve['tiles']
            lines.append(
                '%s & $%g$ & %.2f & %.2f & %.2f & %.2f & $%.0f\\%%$ \\\\'
                % (
                    title if index == 0 else '',
                    ratio * 1e4,
                    ten['rate'],
                    twelve['rate'],
                    fixed['rate'],
                    now['rate'],
                    100 * now['bytes'] / twelve['bytes'],
                )
            )
        lines.append(r'\midrule')
    for index, ratio in enumerate(FURTHER_RATIOS):
        four = mesh_pool(meshes, meta, 'four', ratio)
        six = mesh_pool(meshes, meta, 'six', ratio)
        fixed = sparse_mesh_pool(sparse, meta, ratio)
        now = sparse_mesh_pool(computed_meshes, meta, ratio)
        lines.append(
            '%s & $%g$ & %.2f & %.2f & %.2f & %.2f & $%.0f\\%%$ \\\\'
            % (
                'Classic meshes' if index == 0 else '',
                ratio * 1e4,
                four['rate'],
                six['rate'],
                fixed['rate'],
                now['rate'],
                100 * now['bytes'] / six['bytes'],
            )
        )
    (OUT / 'table_further.tex').write_text('\n'.join(lines) + '\n')


def sparse_tables(tiled, fields, whole):
    """Supplement: the tiled fields and the whole meshes with the sparse stage."""
    lines = []
    for group in ('dyn3dgs', 'water3d'):
        if lines:
            lines.append(r'\midrule')
        for field in sorted({r['field'] for r in fields if r['group'] == group}):
            cells = [SCENE.get(field, field)]
            for ratio in FURTHER_RATIOS:
                twelve = tiled_pool(tiled, group, 'with-bases', ratio, field)
                full = tiled_pool(fields, group, 'with-sparse', ratio, field)
                now = tiled_pool(fields, group, 'sparse', ratio, field)
                # The default's rows are among those of with-sparse, tile by tile.
                assert full['bytes'] <= now['bytes']
                cells += ['%.2f' % twelve['rate'], '%.2f' % full['rate'], '%.2f' % now['rate']]
            lines.append(' & '.join(cells) + r' \\')
    (OUT / 'table_sparse_fields.tex').write_text('\n'.join(lines) + '\n')
    lines = []
    for title, group in (('Classic meshes', 'sumner'), ('Captured sequences', 'ama')):
        if lines:
            lines.append(r'\midrule')
        for index, ratio in enumerate(FURTHER_RATIOS):
            cells = [title if index == 0 else '', '$%g$' % (ratio * 1e4)]
            for profile in ('with-sparse-rig', 'sparse-rig'):
                part = [
                    r
                    for r in whole
                    if (r['group'], r['profile'], r['ratio']) == (group, profile, ratio)
                ]
                assert len(part) == dict(sumner=5, ama=10)[group]
                size = sum(r['bytes'] for r in part)
                cells.append('%.2f' % (8 * size / sum(r['vertices'] * r['frames'] for r in part)))
            cells.append('%d' % sum(r['tiles'] for r in part))
            cells.append('%.0f' % max(r['max_tile_seconds'] for r in part))
            lines.append(' & '.join(cells) + r' \\')
    (OUT / 'table_sparse_whole.tex').write_text('\n'.join(lines) + '\n')


def _table(name):
    with (DATA / name).open(newline='') as handle:
        return list(csv.DictReader(handle))


def load_spectrum(sparse, fields, whole):
    """The pilot of the rank estimate and the fourth round on the fields outside the study.

    Every cell of the round is checked against the cell of the round before
    it: the same field and tolerance with the rows at rank 16, 32 and 64.
    """
    for name, digest in SPECTRUM_SHA256.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    plan = json.loads((DATA / 'spectrum_plan.json').read_text())
    assert plan['status'] == 'written before any job of this run started'
    pilot = _table('spectrum_pilot_ranks.csv')
    for row in pilot:
        for key in ('rank', 'bytes', 'selected_bytes'):
            row[key] = int(row[key])
        row['estimated_bytes'] = float(row['estimated_bytes'])
    cases = {}
    for row in pilot:
        cases.setdefault((row['dataset'], row['sample_id'], row['setting']), []).append(row)
    assert len(cases) == 36 and len(pilot) == 252
    # The estimate's rank against the smallest measured archive, case by case.
    exact, regret = {'cloth': 0, 'dt4d': 0}, {'cloth': 0.0, 'dt4d': 0.0}
    for (dataset, _, _), rows in cases.items():
        best = min(rows, key=lambda r: r['bytes'])
        pick = min(rows, key=lambda r: r['estimated_bytes'])
        exact[dataset] += pick['rank'] == best['rank']
        regret[dataset] = max(regret[dataset], pick['bytes'] / best['bytes'] - 1)
    assert exact == {'cloth': 15, 'dt4d': 16}, exact
    assert 0.043 < regret['cloth'] < 0.044 and regret['dt4d'] < 0.003, regret
    # The best rank on cloth is above the earlier list in 16 of 18 cases; on the
    # characters the best listed rank is within 2.1% of the best measured one.
    off = [
        min(rows, key=lambda r: r['bytes'])
        for (dataset, _, _), rows in cases.items()
        if dataset == 'cloth'
    ]
    assert sum(r['rank'] > 64 for r in off) == 16 and max(r['rank'] for r in off) == 384
    for (dataset, _, _), rows in cases.items():
        if dataset == 'dt4d':
            listed = min(r['bytes'] for r in rows if r['rank'] in (16, 32, 64))
            assert listed < 1.021 * min(r['bytes'] for r in rows)
    held = _table('spectrum_pilot_heldout.csv')
    right, worst = 0, 0.0
    for row in held:
        size = {k: int(row['bytes%d' % k]) for k in (16, 32, 64)}
        pick = min(size, key=lambda k: float(row['estimate%d' % k]))
        right += size[pick] == min(size.values())
        worst = max(worst, size[pick] / min(size.values()) - 1)
    # The two misses cost 0.3% and 1.3%.
    assert (len(held), right) == (152, 150) and 0.013 < worst < 0.014

    meshes = _table('spectrum_meshes.csv')
    before = {(r['sample_id'], r['ratio']): r for r in sparse}
    assert len(meshes) == len(sparse) == 280
    for row in meshes:
        row['ratio'] = float(row['ratio'])
        for key in ('positions', 'bytes', 'fixed_rank_bytes'):
            row[key] = int(row[key])
        old = before[(row['sample_id'], row['ratio'])]
        assert (old['bytes'], old['selected']) == (row['fixed_rank_bytes'], row['fixed_rank_selected'])
        # The three rows with a rig are the same in both lists.
        for label in ('rig32+basis64+sparse', 'rig64+basis64+sparse', 'rig64+sparse'):
            assert row[label] == old[label], (row['sample_id'], label)
    larger = [r for r in meshes if r['bytes'] > r['fixed_rank_bytes']]
    smaller = [r for r in meshes if r['bytes'] < r['fixed_rank_bytes']]
    assert (len(larger), len(smaller)) == (14, 179)
    assert max(r['bytes'] / r['fixed_rank_bytes'] for r in larger) < 1.02
    tiled = _table('spectrum_tiled.csv')
    earlier = {
        (r['group'], r['field'], r['ratio']): r for r in fields if r['profile'] == 'sparse'
    }
    assert len(tiled) == len(earlier) == 36
    for row in tiled:
        row['ratio'] = float(row['ratio'])
        for key in ('tracks', 'frames', 'tiles', 'bytes', 'fixed_rank_bytes'):
            row[key] = int(row[key])
        for key in ('seconds', 'max_tile_seconds', 'worst_over_epsilon', 'fixed_rank_seconds'):
            row[key] = float(row[key])
        row['winners'] = json.loads(row['winners'])
        row['profile'] = 'computed'
        old = earlier[(row['group'], row['field'], row['ratio'])]
        assert old['bytes'] == row['fixed_rank_bytes'] and old['tiles'] == row['tiles']
        assert row['worst_over_epsilon'] <= 1 and sum(row['winners'].values()) == row['tiles']
        assert row['max_tile_seconds'] < 60
    assert max(r['bytes'] / r['fixed_rank_bytes'] for r in tiled) < 1.007
    now = _table('spectrum_tiled_meshes.csv')
    old = {
        (r['group'], r['mesh'], r['ratio']): r for r in whole if r['profile'] == 'sparse-rig'
    }
    assert len(now) == len(old) == 60
    for row in now:
        row['ratio'] = float(row['ratio'])
        for key in ('vertices', 'frames', 'tiles', 'bytes', 'fixed_rank_bytes'):
            row[key] = int(row[key])
        row['max_tile_seconds'] = float(row['max_tile_seconds'])
        assert float(row['worst_over_epsilon']) <= 1
        assert old[(row['group'], row['mesh'], row['ratio'])]['bytes'] == row['fixed_rank_bytes']
    assert max(r['bytes'] / r['fixed_rank_bytes'] for r in now) < 1.004
    return cases, meshes, tiled, now


def spectrum_figure(cases):
    """Measured archive size against the rank of the linear base, and the estimate's pick."""
    plt.rcParams.update({'font.size': 7.5, 'font.family': 'serif', 'pdf.fonttype': 42})
    fig, grid = plt.subplots(2, 6, figsize=(7.1, 2.9), sharey='row')
    handles = None
    for axes, dataset in zip(grid, ('cloth', 'dt4d')):
        fields = [key for key in cases if key[0] == dataset and key[2] == 'strict-2']
        fields.sort(key=lambda key: list(FIELD).index(key[1]))
        for axis, key in zip(axes, fields):
            rows = sorted(cases[key], key=lambda r: r['rank'])
            at64 = next(r for r in rows if r['rank'] == 64)
            ranks = [r['rank'] for r in rows]
            a = axis.plot(
                ranks, [r['bytes'] / at64['bytes'] for r in rows], '-o', color='#0b5fa5', ms=3, lw=1
            )[0]
            b = axis.plot(
                ranks,
                [r['estimated_bytes'] / at64['estimated_bytes'] for r in rows],
                '--',
                color='#d6336c',
                lw=1,
            )[0]
            pick = min(rows, key=lambda r: r['estimated_bytes'])
            c = axis.plot(
                [pick['rank']],
                [pick['bytes'] / at64['bytes']],
                's',
                mfc='none',
                mec='#d6336c',
                ms=7,
                mew=1.2,
            )[0]
            handles = (a, b, c)
            axis.set_xscale('log', base=2)
            axis.set_xticks([16, 64, 256] if dataset == 'cloth' else [16, 32, 64, 128])
            axis.xaxis.set_major_formatter(FormatStrFormatter('%g'))
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.set_title(FIELD[key[1]], fontsize=7.5, pad=2)
            axis.grid(True, lw=0.3, alpha=0.5)
            axis.set_ylim((0.6, 1.6) if dataset == 'cloth' else (0.9, 1.6))
        axes[0].set_ylabel('size / size at rank 64')
    for axis in grid[1]:
        axis.set_xlabel('rank')
    fig.legend(
        handles,
        ('measured archive', 'estimate', "the estimate's rank"),
        loc='lower center',
        ncol=3,
        frameon=False,
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.3, h_pad=0.6)
    fig.savefig(OUT / 'spectrum_rank.pdf')
    plt.close(fig)


def spectrum_table(meshes, tiled, whole, sparse, meta):
    """Fixed ranks against the computed rank on every source outside the study.

    The classic ranges are counted as in the main text, with the triangles
    that join two ranges stored raw.
    """
    sources = (
        ('19 further characters', meshes, lambda r: r['dataset'] in HOLDOUT_GROUPS, 'positions'),
        ('16 ranges of classic meshes', meshes, lambda r: r['dataset'] == 'sumner', 'positions'),
        ('5 Gaussian scenes, tiled', tiled, lambda r: r['group'] == 'dyn3dgs', None),
        ('4 fluid trajectories, tiled', tiled, lambda r: r['group'] == 'water3d', None),
        ('5 classic meshes, whole', whole, lambda r: r['group'] == 'sumner', None),
        ('10 captured sequences, whole', whole, lambda r: r['group'] == 'ama', None),
    )
    lines, rates = [], {}
    for title, table, keep, key in sources:
        cells = [title]
        for ratio in FURTHER_RATIOS:
            part = [r for r in table if keep(r) and r['ratio'] == ratio]
            assert len(part) == int(title.split()[0])
            if key:
                slots = sum(r[key] for r in part)
            elif 'tracks' in part[0]:
                slots = sum(r['tracks'] * r['frames'] for r in part)
            else:
                slots = sum(r['vertices'] * r['frames'] for r in part)
            old = 8 * sum(r['fixed_rank_bytes'] for r in part) / slots
            new = 8 * sum(r['bytes'] for r in part) / slots
            if 'ranges' in title:
                old = sparse_mesh_pool(sparse, meta, ratio)['rate']
                new = sparse_mesh_pool(meshes, meta, ratio)['rate']
            rates[(title, ratio)] = (old, new)
            cells += ['%.2f' % old, '%.2f' % new]
        lines.append(' & '.join(cells) + r' \\')
    (OUT / 'table_spectrum.tex').write_text('\n'.join(lines) + '\n')
    return rates


def further_fields_table(tiled, groups, name):
    """Supplement: every tiled field, ten and twelve members at four tolerances."""
    lines = []
    for group in groups:
        fields = sorted({r['field'] for r in tiled if r['group'] == group})
        if lines:
            lines.append(r'\midrule')
        for field in fields:
            first = tiled_pool(tiled, group, 'with-bases', FURTHER_RATIOS[0], field)
            cells = [
                SCENE.get(field, field),
                format(first['tracks'], ',').replace(',', '{,}'),
                '%d' % first['tiles'],
            ]
            for ratio in FURTHER_RATIOS:
                ten = tiled_pool(tiled, group, 'balanced', ratio, field)
                twelve = tiled_pool(tiled, group, 'with-bases', ratio, field)
                cells += ['%.2f' % ten['rate'], '%.2f' % twelve['rate']]
            lines.append(' & '.join(cells) + r' \\')
    (OUT / name).write_text('\n'.join(lines) + '\n')


def further_mesh_tables(meshes, meta):
    """Supplement: the classic meshes per sequence and pooled over all tolerances."""
    lines = []
    for name, title in SEQUENCE.items():
        row = meta[name]
        four, five, six = (mesh_pool(meshes, meta, m, 5e-4, name) for m in ('four', 'five', 'six'))
        lines.append(
            '%s & %s & %d & %d & %.2f & %.2f & %.2f & %d & %.3f & %.0f \\\\'
            % (
                title,
                format(row['vertices'], ',').replace(',', '{,}'),
                row['frames'],
                row['parts'],
                four['rate'],
                five['rate'],
                six['rate'],
                six['rig'],
                six['kg'],
                six['seconds'],
            )
        )
    (OUT / 'table_further_meshes.tex').write_text('\n'.join(lines) + '\n')
    lines = []
    for ratio in sorted({r['ratio'] for r in meshes}):
        four, five, six = (mesh_pool(meshes, meta, m, ratio) for m in ('four', 'five', 'six'))
        lines.append(
            '$%g$ & %.2f & %.2f & %.2f & $%.0f\\%%$ & $%.0f\\%%$ & %d & %.3f \\\\'
            % (
                ratio * 1e4,
                four['rate'],
                five['rate'],
                six['rate'],
                100 * six['bytes'] / five['bytes'],
                100 * six['bytes'] / four['bytes'],
                six['rig'],
                six['kg'],
            )
        )
    (OUT / 'table_further_mesh_pooled.tex').write_text('\n'.join(lines) + '\n')


def further_dev_table(dev):
    """Supplement: the four point-field base profiles on tiles of the development scene."""
    profiles = ('basis64', 'morton-basis64', 'rig64-basis64', 'morton-rig64-basis64')
    lines = []
    for ratio in FURTHER_RATIOS:
        cells = ['$%g$' % (ratio * 1e4)]
        for profile in profiles:
            values = sorted(
                int(r['bytes']) / int(r['ten_member_bytes'])
                for r in dev
                if float(r['ratio']) == ratio and r['profile'] == profile and r['bytes']
            )
            middle = values[len(values) // 2]
            if len(values) % 2 == 0:
                middle = (middle + values[len(values) // 2 - 1]) / 2
            cells.append('$%.0f\\%%$ (%d)' % (100 * middle, len(values)))
        lines.append(' & '.join(cells) + r' \\')
    (OUT / 'table_further_dev.tex').write_text('\n'.join(lines) + '\n')


def basis_field_table(sweep):
    """Every mesh field at the middle tolerance: bytes, winner and time."""
    lines = []
    middle = [r for r in sweep if float(r['ratio']) == 5e-4]
    for index, (dataset, _) in enumerate(DATASETS[1:]):
        if index:
            lines.append(r'\midrule')
        for sample, name in FIELD.items():
            pair = {r['members']: r for r in middle if r['sample_id'] == sample}
            if pair['four']['dataset'] != dataset:
                continue
            four, five = pair['four'], pair['five']
            lines.append(
                '%s & %s & %s & %s & $%.0f\\%%$ & %.1f & %.1f \\\\'
                % (
                    name,
                    format(four['bytes'], ',').replace(',', '{,}'),
                    format(five['bytes'], ',').replace(',', '{,}'),
                    MEMBER[five['selected']].replace('Morton', 'M').replace('lattice', 'L'),
                    100 * five['bytes'] / four['bytes'],
                    four['seconds'],
                    five['seconds'],
                )
            )
    (OUT / 'table_basis_fields.tex').write_text('\n'.join(lines) + '\n')


def study_checks(rows, fields, computed_tiled, computed_meshes):
    """The numbers the main text quotes for the shipped selectors on the study fields."""
    middle = {d: at(rows, d, 'selector', STRICT[d][2]) for d, _ in DATASETS}
    earlier = {d: at(rows, d, 'selector-mdz', STRICT[d][2]) for d, _ in DATASETS}
    fixed = {d: at(rows, d, 'selector-fixed', STRICT[d][2]) for d, _ in DATASETS}
    names = [d for d, _ in DATASETS]

    def cells(pattern, values):
        return [pattern % v for v in values]

    rate = [middle[d]['rate_bits_per_observed_XYZ'] for d in names]
    assert cells('%.2f', rate) == ['1.29', '3.40', '1.87']
    assert cells('%.0f', [96 / r for r in rate]) == ['75', '28', '51']
    share = [middle[d]['complete_bytes'] / earlier[d]['complete_bytes'] for d in names]
    assert cells('%.0f', [100 * v for v in share]) == ['47', '68', '64']
    for dataset in names:
        (now,) = [r for r in series(rows, dataset, 'selector') if r['coarse'] == '0.01']
        (old,) = [r for r in series(rows, dataset, 'selector-mdz') if r['coarse'] == '0.01']
        assert '%.0f' % (100 * now['complete_bytes'] / old['complete_bytes']) == '44'
    # Plain MDZ, the same base at rank 64, and lossless video planes against the selector.
    against = lambda d, name: at(rows, d, name, STRICT[d][2])['complete_bytes'] / middle[d]['complete_bytes']
    assert cells('%.1f', [against(d, 'mdz') for d in ('cloth', 'dt4d')]) == ['2.0', '4.3']
    assert '%.0f' % (100 * against('cloth', 'sparse-basis') - 100) == '21'
    assert cells('%.1f', [against(d, 'hevc-byteplanes-v4') for d in ('cloth', 'growfields', 'dt4d')]) == ['2.1', '6.3', '7.1']
    # The computed-rank row alone: 3 to 5% above the selection on the characters,
    # in about a fifth of the time on both mesh datasets.
    for dataset, low, high in (('cloth', 0.21, 0.27), ('dt4d', 0.17, 0.2)):
        for ceiling in STRICT[dataset]:
            alone = at(rows, dataset, 'sparse-spectrum', ceiling)
            mine = at(rows, dataset, 'selector', ceiling)
            assert low < alone['verified_encode_seconds'] / mine['verified_encode_seconds'] < high
            if dataset == 'dt4d':
                assert 1.03 < alone['complete_bytes'] / mine['complete_bytes'] < 1.05
    # Cloth at the tightest tolerance and at the middle one, against the earlier selectors.
    tight = [at(rows, 'cloth', name, STRICT['cloth'][0])['complete_bytes'] for name in ('selector-mdz', 'selector-fixed', 'selector')]
    assert cells('%.0f', [100 - 100 * tight[1] / tight[0], 100 - 100 * tight[2] / tight[0]]) == ['5', '20']
    mid = [d['cloth']['complete_bytes'] for d in (earlier, fixed, middle)]
    assert cells('%.0f', [100 - 100 * mid[1] / mid[0], 100 - 100 * mid[2] / mid[1]]) == ['18', '17']
    assert cells('%.2f', [d['cloth']['rate_bits_per_observed_XYZ'] for d in (earlier, fixed, middle)]) == ['4.99', '4.11', '3.40']
    # Times at the middle tolerance: the selection, the row alone, and one cold decode.
    encode = [middle[d]['verified_encode_seconds'] for d in names]
    assert cells('%.1f', encode[:1]) + cells('%.0f', encode[1:]) == ['3.8', '253', '111']
    assert cells('%.0f', [encode[1] / 6, encode[2] / 6]) == ['42', '18']
    assert cells('%.0f', [fixed[d]['verified_encode_seconds'] / 6 for d in ('cloth', 'dt4d')]) == ['54', '22']
    alone = [at(rows, d, 'sparse-spectrum', STRICT[d][2])['verified_encode_seconds'] for d in ('cloth', 'dt4d')]
    before = [at(rows, d, 'sparse-basis', STRICT[d][2])['verified_encode_seconds'] for d in ('cloth', 'dt4d')]
    assert cells('%.0f', alone + before) == ['57', '20', '41', '15']
    decode = [middle[d]['sourcefree_decode_seconds'] for d in names]
    assert cells('%.2f', decode) == ['0.08', '2.23', '1.00']
    assert cells('%.2f', [decode[1] / 6, fixed['cloth']['sourcefree_decode_seconds'] / 6]) == ['0.37', '0.26']
    tightest = [at(rows, 'cloth', n, STRICT['cloth'][0])['sourcefree_decode_seconds'] for n in ('selector', 'selector-fixed')]
    assert cells('%.1f', tightest + [fixed['cloth']['sourcefree_decode_seconds']]) == ['3.4', '1.4', '1.5']
    loose = [r['sourcefree_decode_seconds'] for d in ('cloth', 'dt4d') for r in series(rows, d, 'selector') if r['coarse'] == '0.01']
    assert cells('%.1f', loose) == ['0.8', '0.5']
    # The one place where a list that keeps the author rows is smaller: the
    # Gaussian scenes at the tightest tolerance.
    for ratio in FURTHER_RATIOS:
        longer = tiled_pool(fields, 'dyn3dgs', 'with-sparse', ratio)['bytes']
        mine = tiled_pool(computed_tiled, 'dyn3dgs', 'computed', ratio)['bytes']
        assert (mine > longer) == (ratio == 1e-4)
        assert ratio != 1e-4 or '%.1f' % (100 * mine / longer - 100) == '1.8'
    # The one path of the profile ``fast`` on the held-out characters, at the
    # five strict tolerances: 2 to 8% above the selection in total, 30% at worst.
    totals, worst = [], 0.0
    for ratio in sorted({float(r['ratio']) for r in computed_meshes})[:5]:
        pool = [r for r in computed_meshes if r['dataset'] in HOLDOUT_GROUPS and float(r['ratio']) == ratio]
        assert len(pool) == 19
        sizes = [int(r['basis+sparse']) for r in pool]
        totals.append(sum(sizes) / sum(int(r['bytes']) for r in pool))
        worst = max(worst, max(size / int(r['bytes']) for size, r in zip(sizes, pool)))
    assert 1.02 < min(totals) and max(totals) < 1.08 and 1.30 < worst < 1.305


def main():
    OUT.mkdir(exist_ok=True)
    rows = load()
    assert len(rows) == 201, len(rows)
    sweep = load_basis(rows)
    timed = load_timing(rows)
    rows, added = current(rows)
    timed = [r for r in timed if r['series'] != 'selector']
    main_figure(rows)
    time_figure(timed + added)
    cases, earlier = load_cases()
    choices_table(cases)
    corrections_table(cases)
    figure(rows, 'rms_percent_D0', 'RMS error (% of initial diagonal)', 'rd_rms_all')
    figure(rows, 'max_error_percent_D0', 'worst error (% of initial diagonal)', 'rd_max')
    middle_table(rows)
    for dataset, _ in DATASETS:
        full_table(rows, dataset)
    coarse_table(rows)
    video_table(rows)
    basis_figure(sweep)
    basis_table(sweep, ('cloth', 'dt4d'), 'table_basis.tex')
    held = load_holdout(sweep)
    basis_table(held, HOLDOUT_GROUPS, 'table_basis_holdout.tex')
    winner_map(sweep, held)
    basis_field_table(sweep)
    rig = load_rig(RIG, RIG_SHA256, sweep, 36, 1)
    rig_table(rig, ('ama', 'dt4d', 'cloth'), 'table_rig.tex', False)
    assert hashlib.sha256(RIG_PLAN.read_bytes()).hexdigest() == RIG_PLAN_SHA256
    rig_held = load_rig(RIG_HOLDOUT, RIG_HOLDOUT_SHA256, held, 19, 0)
    assert {r['sample_id'] for r in rig_held} == {r['sample_id'] for r in held}
    rig_table(rig_held, HOLDOUT_GROUPS, 'table_rig_holdout.tex', True)
    tiled, meshes, meta, dev = load_further()
    sparse, fields, whole = load_sparse(held, meshes, tiled)
    pilot, spectrum_meshes, spectrum_tiled, spectrum_whole = load_spectrum(sparse, fields, whole)
    ablation_table(held, rig_held, sparse, spectrum_meshes)
    further_table(tiled, meshes, meta, sparse, fields, spectrum_meshes, spectrum_tiled)
    sparse_tables(tiled, fields, whole)
    spectrum_figure(pilot)
    rates = spectrum_table(spectrum_meshes, spectrum_tiled, spectrum_whole, sparse, meta)
    study_checks(rows, fields, spectrum_tiled, spectrum_meshes)
    for key, (old, new) in rates.items():
        print('%-30s %-7g %.2f -> %.2f  (%.3f)' % (key[0], key[1], old, new, new / old))
    further_fields_table(tiled, ('dyn3dgs-dev', 'dyn3dgs'), 'table_further_gaussians.tex')
    further_fields_table(tiled, ('water3d',), 'table_further_particles.tex')
    further_mesh_tables(meshes, meta)
    further_dev_table(dev)
    print('wrote', sorted(p.name for p in OUT.iterdir()))


if __name__ == '__main__':
    main()

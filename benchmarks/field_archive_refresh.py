"""Refresh retained complete-field packets without refitting their geometry.

Old packets are immutable. A first process decodes before loading source arrays,
adds counted original-topology identity framing when required, and writes a new
packet. A separate cold process decodes and audits that final packet. Reported
formation time is adaptation time, never a replacement encoding measurement.
The separate byteplanes-v4 mode measures 13 genuinely new GPU encodes instead.
"""

from __future__ import annotations
import argparse
import copy
import fcntl
import math
import os
from pathlib import Path
import resource
import shutil
import time
import zipfile

from trajectory_common.study_runtime import (
    load,
    dump,
    pin,
    verify_files,
    disk_bytes,
    disk_inventory,
    environment,
    THREADS,
    verify_study_binding,
    sha,
)
from trajectory_common.source_inventory import source_paths
from trajectory_common.experiment_runtime import install_limits, execute_worker, supervise_result

ROOT = Path(__file__).resolve().parents[1]
MODES = ('retained', 'byteplanes-v4')
CASE_SLICES = ('all', 'tail179')
OBSERVED_WITNESS_FIELDS = ('positions', 'times', 'valid', 'track_ids', 'organ_labels')
SOURCE_OPTIONS = dict(
    files=(
        'benchmarks/__init__.py',
        'benchmarks/field_audit.py',
        'benchmarks/field_archive_refresh.py',
        'benchmarks/field_archive_refresh_worker.py',
    ),
    asset_directories=('LICENSES',),
)
LIMITS = dict(
    one_cpu=True,
    parent_soft_address_space_bytes=256 << 20,
    parent_hard_address_space_bytes=2 << 30,
    worker_soft_address_space_bytes=2 << 30,
    worker_hard_address_space_bytes=2 << 30,
    author_child_address_space_bytes=768 << 20,
    max_work_bytes=256 << 20,
    trial_cpu_upper_bound_seconds=180,
    trial_wall_seconds=180,
    case_wall_seconds=180,
    study_wall_seconds=3600,
    study_disk_cap_bytes=2 << 30,
    transient_disk_reserve_bytes=128 << 20,
)
EXPECTED_COHORTS = {
    'mesh-baselines': 660,
    'grow-safe-plain-baselines': 10,
    'native12-lossless-controls': 13,
    'native8-retained': 156,
}
MESH_METHODS = (
    'hrtc',
    'mdz',
    'mdz-combined',
    'mdz-lattice',
    'mdz-morton',
    'mixpiece',
    'native-auto',
    'native-bitplanes',
    'pfpl',
    'sperr',
    'sperr-lattice',
)
MESH_RATIOS = (0.0001, 0.0002, 0.0005, 0.00075, 0.001)
GROW_EPSILONS = (0.125, 0.25, 0.5, 1.0, 2.0)
MAX_DISK_ENTRIES = 24000
PARENT_CPU_RESERVE_SECONDS = 10.0


def parent_cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def check_parent_cpu():
    cap = resource.getrlimit(resource.RLIMIT_CPU)[0]
    cap = 240.0 if cap == resource.RLIM_INFINITY else min(240.0, float(cap))
    if parent_cpu_seconds() >= max(1.0, cap - PARENT_CPU_RESERVE_SECONDS):
        raise TimeoutError('Coordinator CPU reserve reached before hard limit')


class StudyDiskLedger:
    """Exact allowed-writer accounting, reconciled by one full walk per case.

    Trusted workers write only their fresh phase/TMPDIR subtree and shared
    result-owned cache. Completed phase trees are sealed after their process
    group exits. The controller accounts its summary/progress replacements.
    Every poll still checks the full byte/entry cap and deadline; it need not
    walk every earlier immutable trial. Full reconciliation rejects unexpected
    writes outside these scopes rather than silently adopting them.
    """

    def __init__(self, root, limits):
        self.root = Path(root).resolve()
        self.limits = limits
        self.active = None
        self.cache = self.root / 'cache'
        self.monitor_cpu_seconds = 0.0
        self.reconcile_cpu_seconds = 0.0
        self.full_reconciliations = 0
        self.parent_files = {}
        tick = parent_cpu_seconds()
        full = self._inventory(self.root)
        cache = self._cache_inventory()
        self.reconcile_cpu_seconds += parent_cpu_seconds() - tick
        self.full_reconciliations = 1
        self.sealed = {k: full[k] - cache[k] for k in ('bytes', 'entries')}
        self.trials_present = (self.root / 'trials').is_dir()
        for name in ('summary.json', 'progress.json', 'supervisor-final.json'):
            self.parent_files[name] = self._parent_file(name)
        self.last_total = full
        self._admit(full)

    def _inventory(self, path):
        relative = Path(path).relative_to(self.root)
        if Path(path).exists() and not Path(path).is_dir():
            raise ValueError('Study writer scope must be a directory')
        return disk_inventory(
            path, max_entries=MAX_DISK_ENTRIES, max_depth=32 - len(relative.parts)
        )

    def _cache_inventory(self):
        value = self._inventory(self.cache)
        value['entries'] += int(self.cache.exists())
        return value

    def _parent_file(self, name):
        path = self.root / name
        if path.is_symlink() or path.exists() and not path.is_file():
            raise ValueError('Controller metadata must be a regular file')
        return dict(bytes=path.stat().st_size if path.exists() else 0, entries=int(path.exists()))

    def _admit(self, total):
        # Atomic JSON replacement creates one temporary directory entry and at
        # most16MiB of bytes; its bytes fit the existing128MiB transient reserve.
        if total['entries'] + 1 > MAX_DISK_ENTRIES:
            raise MemoryError('Combined study entries including atomic metadata reserve exceed cap')
        if (
            total['bytes'] + self.limits['transient_disk_reserve_bytes']
            > self.limits['study_disk_cap_bytes']
        ):
            raise MemoryError('Study disk cap including transient reserve')

    def begin(self, folder):
        folder = Path(folder).resolve()
        if self.active is not None or folder.parent != self.root / 'trials' or folder.exists():
            raise ValueError('One fresh direct trial directory required')
        if not self.trials_present:
            self.sealed['entries'] += 1
            self.trials_present = True
        self.active = folder

    def total(self, *, check=True):
        tick = parent_cpu_seconds()
        cache = self._cache_inventory()
        total = dict(self.sealed)
        for key in total:
            total[key] += cache[key]
        if self.active is not None:
            active = self._inventory(self.active)
            active['entries'] += 1
            for key in total:
                total[key] += active[key]
        self.monitor_cpu_seconds += parent_cpu_seconds() - tick
        self.last_total = total
        if check:
            self._admit(total)
        return total

    def seal(self, *, check=True):
        if self.active is None:
            return
        active = self._inventory(self.active)
        active['entries'] += 1
        for key in self.sealed:
            self.sealed[key] += active[key]
        self.active = None
        self.total(check=check)

    def parent_write(self, name):
        if name not in self.parent_files:
            raise ValueError('Unknown controller metadata writer')
        current = self._parent_file(name)
        previous = self.parent_files[name]
        for key in self.sealed:
            self.sealed[key] += current[key] - previous[key]
        self.parent_files[name] = current

    def reconcile(self, *, check=True):
        if self.active is not None:
            raise ValueError('Reconciliation requires an exited/sealed worker')
        tick = parent_cpu_seconds()
        expected = self.total(check=False)
        actual = self._inventory(self.root)
        self.reconcile_cpu_seconds += parent_cpu_seconds() - tick
        self.full_reconciliations += 1
        if actual != expected:
            raise ValueError('Unexpected writes outside active phase/cache/controller ledger')
        self.last_total = actual
        if check:
            self._admit(actual)
        return actual


def limits_for(mode):
    if mode not in MODES:
        raise ValueError('Unknown refresh mode')
    return dict(
        LIMITS,
        **(
            dict(
                parent_hard_address_space_bytes=8 << 30,
                worker_hard_address_space_bytes=8 << 30,
                gpu_helper_hard_address_space_bytes=8 << 30,
                gpu_torch_allocator_bytes=512 << 20,
            )
            if mode == 'byteplanes-v4'
            else {}
        ),
    )


def _same_source(a, b):
    names = (
        'input_files',
        'semantic_files',
        'source_shape',
        'source_dtype',
        'record_scope',
        'initial_bbox_diagonal',
        'visibility',
        'topology',
        'organ_labels',
        'track_ids',
    )
    if any(a.get(k) != b.get(k) for k in names):
        raise ValueError('Historical cases disagree on original source identity')


def _source_case(case):
    result = copy.deepcopy(case)
    for name in (
        'case_id',
        'variant_id',
        'bit_depth',
        'crf',
        'lossless',
        'sample_layout',
        'candidate',
        'phase_kind',
        'ordering',
        'archive_kind',
        'epsilon',
        'epsilon_ratio',
        'acceptance_scope',
        'exploration_epsilon_formula',
    ):
        result.pop(name, None)
    return result


def _field_cases(old_manifest):
    fields = {}
    for c in old_manifest['cases']:
        key = (c['dataset'], c['sample_id'])
        if key in fields:
            _same_source(fields[key], c)
        else:
            fields[key] = _source_case(c)
    if len(fields) != 13 or {
        d: sum(k[0] == d for k in fields) for d in ('growfields', 'cloth', 'dt4d')
    } != {'growfields': 1, 'cloth': 6, 'dt4d': 6}:
        raise ValueError('Expected unchanged original1/6/6 source fields')
    return fields


def _historical_row(packet, inventory, cache):
    original = inventory['protocols'][packet['protocol_sha256']]
    report = original['report_path']
    if report not in cache:
        if sha(report) != original['report_sha256']:
            raise ValueError('Original accepted report identity changed')
        cache[report] = load(report)
    data = cache[report]
    for r in data.get('rows', data.get('cases', [])):
        path = r.get('archive_path') or r.get('encode', {}).get('archive_path')
        if path == packet['archive']['path']:
            return r
    raise ValueError('Accepted packet missing from original report')


def _witness(row, cohort):
    encoded = row.get('encode', {})
    fields = encoded.get('decoded_fields') or row.get('decode', {}).get('decoded_fields')
    if fields is not None:
        five = set(OBSERVED_WITNESS_FIELDS)
        if set(fields) == five and cohort == 'grow-safe-plain-baselines':
            return dict(kind='observed-five-fields-v1', fields=fields)
        if set(fields) != five | {'triangles'}:
            raise ValueError('Original decoded field descriptor convention is unsupported')
        return dict(kind='record-fields-v1', fields=fields)
    digest = row.get('decoded_sha256') or row.get('warmup_decoded_sha256')
    if digest is None:
        raise ValueError('Original accepted decoded witness missing')
    if cohort != 'mesh-baselines':
        raise ValueError('Complete original record witness required')
    return dict(kind='legacy-mesh-arrays-v1', sha256=digest)


def workspace_admission(case):
    """Reserve source/audit arrays and held old/new packet framing together."""
    source_bytes = sum(
        case['input_files'][name]['bytes']
        for name in case['semantic_files'].values()
        if name is not None
    )
    packet_bytes = case['old_packet']['bytes'] if case.get('old_packet') else 0
    if any(type(v) is not int or v < 0 for v in (source_bytes, packet_bytes)):
        raise ValueError('Nonnegative explicit original field/packet extents required')
    needed = source_bytes * 6 + packet_bytes * 6 + (16 << 20)
    if needed > LIMITS['max_work_bytes']:
        raise MemoryError('Retained source/audit/packet framing copies exceed256MiB workspace')
    return needed


def validate_cases(cases, mode, *, case_slice='all'):
    if case_slice not in CASE_SLICES or mode == 'byteplanes-v4' and case_slice != 'all':
        raise ValueError('Case slice incompatible with fixed study mode')
    if len({c['case_id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate refresh cases')
    fields = {(c['dataset'], c['sample_id']) for c in cases}
    if len(fields) != 13 or {
        d: sum(k[0] == d for k in fields) for d in ('growfields', 'cloth', 'dt4d')
    } != {'growfields': 1, 'cloth': 6, 'dt4d': 6}:
        raise ValueError('Exactly original1/6/6 fields required')
    for case in cases:
        workspace_admission(case)
    if mode == 'byteplanes-v4':
        if len(cases) != 13:
            raise ValueError('Exactly thirteen fresh byte-plane cases required')
        for c in cases:
            eps = 0.5 if c['dataset'] == 'growfields' else 0.0005 * c['initial_bbox_diagonal']
            if (
                c['method'] != 'plas-hevc-byteplanes-v4'
                or c['epsilon'] != eps
                or c['ordering'] != 'plas-cuda'
            ):
                raise ValueError('Fresh byte-plane fixed policy differs')
        return
    from collections import Counter

    expected_cohorts = (
        EXPECTED_COHORTS
        if case_slice == 'all'
        else {k: v for k, v in EXPECTED_COHORTS.items() if k != 'mesh-baselines'}
    )
    if Counter(c['cohort'] for c in cases) != expected_cohorts:
        raise ValueError('Expected fixed retained case-slice coverage')
    expected_indices = range(839) if case_slice == 'all' else range(660, 839)
    if [c['original_universe_index'] for c in cases] != list(expected_indices):
        raise ValueError('Original full-universe case indices/order changed')
    expected_order = (
        (['mesh-baselines'] * 660 if case_slice == 'all' else [])
        + ['grow-safe-plain-baselines'] * 10
        + ['native12-lossless-controls'] * 13
        + ['native8-retained'] * 156
    )
    if [c['cohort'] for c in cases] != expected_order:
        raise ValueError('Original retained cohort ordering changed')
    mesh = [c for c in cases if c['cohort'] == 'mesh-baselines']
    expected = {
        (ds, sid, m, r)
        for ds, sid in fields
        if ds != 'growfields'
        for m in MESH_METHODS
        for r in MESH_RATIOS
    }
    if {(c['dataset'], c['sample_id'], c['method'], c['epsilon_ratio']) for c in mesh} != (
        expected if case_slice == 'all' else set()
    ):
        raise ValueError('Incomplete/changed retained mesh catalogue')
    grow = [c for c in cases if c['cohort'] == 'grow-safe-plain-baselines']
    if {(c['method'], c['epsilon']) for c in grow} != {
        (m, e) for m in ('native-temporal', 'hrtc') for e in GROW_EPSILONS
    } or {(c['dataset'], c['sample_id']) for c in grow} != {
        k for k in fields if k[0] == 'growfields'
    }:
        raise ValueError('GrowFields safe plain catalogue differs')
    eight = [c for c in cases if c['cohort'] == 'native8-retained']
    if {(c['dataset'], c['sample_id'], c['sample_layout'], c['crf']) for c in eight} != {
        (ds, sid, l, q)
        for ds, sid in fields
        for l in ('gray', 'rgb')
        for q in (None, 0, 8, 16, 24, 32)
    }:
        raise ValueError('Native8 retained layout/quality coverage differs')
    controls = [c for c in cases if c['cohort'] == 'native12-lossless-controls']
    if len(controls) != 13 or {(c['dataset'], c['sample_id']) for c in controls} != fields:
        raise ValueError('Native12 controls must cover every original field once')


def prepare_cases(inventory, old_summary, old_manifest, *, mode='retained', case_slice='all'):
    if case_slice not in CASE_SLICES or mode == 'byteplanes-v4' and case_slice != 'all':
        raise ValueError('Case slice incompatible with fixed study mode')
    fields = _field_cases(old_manifest)
    if mode == 'byteplanes-v4':
        cases = []
        for (ds, sid), field in fields.items():
            c = copy.deepcopy(field)
            eps = 0.5 if ds == 'growfields' else 0.0005 * c['initial_bbox_diagonal']
            c.update(
                case_id='byteplanes-v4-' + ds + '-' + sid,
                method='plas-hevc-byteplanes-v4',
                cohort='byteplanes-v4-fresh',
                epsilon=eps,
                epsilon_ratio=None if ds == 'growfields' else 0.0005,
                reference_epsilon=eps,
                ordering='plas-cuda',
                variant_id='byteplanes-v4',
                old_packet=None,
                historical_quality=None,
                historical_witness=None,
                candidate='plas-hevc',
                phase_kind='fresh-byteplanes-v4',
                bit_depth=8,
                sample_layout='gray-byteplanes',
                crf=None,
                lossless=True,
                archive_kind='hevc-observed-field-v1' if ds == 'growfields' else 'hevc-mesh-v1',
            )
            cases.append(c)
        validate_cases(cases, mode)
        return cases
    if mode != 'retained' or len(inventory['packets']) != 683 or len(old_summary['rows']) != 156:
        raise ValueError('Expected683 baseline packets and156 native8 packets')
    if not old_summary['all_cases_passed']:
        raise ValueError('Only complete accepted native8 cohort is reusable')
    cache = {}
    cases = []
    for index, p in enumerate(inventory['packets']):
        if not p['archive']['verified'] or p['accepted_status'] != 'pass':
            raise ValueError('Unverified historical packet')
        c = copy.deepcopy(fields[p['dataset'], p['sample_id']])
        row = _historical_row(p, inventory, cache)
        quality = p['historical_independent_audit']
        eps = p['epsilon']
        c.update(
            case_id=f'retained-{index:03d}',
            cohort=p['cohort'],
            method=p['method'],
            epsilon=eps,
            epsilon_ratio=p['epsilon_ratio'],
            reference_epsilon=eps,
            historical_case_id=p.get('case_id'),
            old_packet=dict(
                path=p['archive']['path'],
                bytes=p['archive']['complete_bytes'],
                sha256=p['archive']['sha256'],
            ),
            historical_quality=quality,
            historical_witness=_witness(row, p['cohort']),
            historical_protocol_sha256=p['protocol_sha256'],
            historical_reference_pass=True,
            candidate=p['method'],
            phase_kind='retained-identity-adaptation',
        )
        for key in ('bit_depth', 'crf', 'sample_layout', 'variant_id'):
            if key in p:
                c[key] = p[key]
        if p['cohort'] == 'native12-lossless-controls':
            c.update(bit_depth=12, crf=None, sample_layout='gray', variant_id='native12-lossless')
        else:
            for key in ('bit_depth', 'crf', 'sample_layout', 'variant_id'):
                c.pop(key, None)
        cases.append(c)
    prior = {c['case_id']: c for c in old_manifest['cases']}
    for row in old_summary['rows']:
        if row['status'] != 'pass':
            raise ValueError('Rejected native8 candidate cannot become retained baseline')
        field = prior[row['case_id']]
        c = _source_case(field)
        reference = (
            2.0 if field['dataset'] == 'growfields' else 0.001 * field['initial_bbox_diagonal']
        )
        if (
            row.get('bit_depth') != 8
            or field.get('bit_depth') != 8
            or row['sample_layout'] != field['sample_layout']
            or 'crf' in row
            and row['crf'] != field['crf']
            or row['reference_epsilon'] != reference
            or field['original_max_error_ceiling'] != reference
        ):
            raise ValueError('Historical native8 layout/quality/reference-cap policy differs')
        c.update(
            case_id='retained-' + row['case_id'],
            historical_case_id=row['case_id'],
            cohort='native8-retained',
            method='plas-hevc-native8-' + row['sample_layout'],
            epsilon=row['exploration_epsilon'],
            epsilon_ratio=None,
            reference_epsilon=row['reference_epsilon'],
            historical_reference_pass=row['reference_pass'],
            old_packet=dict(
                path=row['archive_path'], bytes=row['complete_bytes'], sha256=row['archive_sha256']
            ),
            historical_quality=row['independent_audit'],
            historical_witness=_witness(row, 'native8-retained'),
            historical_protocol_sha256=old_summary['protocol_sha256'],
            candidate='hevc-native',
            phase_kind='retained-identity-adaptation',
            bit_depth=8,
            sample_layout=row['sample_layout'],
            crf=field['crf'],
            variant_id=field['variant_id'],
            lossless=field.get('lossless'),
        )
        cases.append(c)
    for index, case in enumerate(cases):
        case['original_universe_index'] = index
    # Always validate all839 before selecting a closed, fixed recovery tail.
    # Original IDs (including descriptive native8 IDs) are never renamed.
    validate_cases(cases, mode)
    if case_slice == 'tail179':
        cases = cases[660:]
    validate_cases(cases, mode, case_slice=case_slice)
    return cases


def verify_binding(protocol, out, case=None, *, protocol_sha256):
    verify_study_binding(
        protocol, out, protocol_sha256=protocol_sha256, source_options=SOURCE_OPTIONS
    )
    dependencies = list(protocol['dependency_files'])
    env = protocol.get('environment')
    if env is not None:
        dependencies += [env['executable']] + [d['metadata'] for d in env['distributions'].values()]
    if case is not None:
        dependencies = dependencies + list(case['input_files'].values())
        if case.get('old_packet'):
            dependencies = dependencies + [case['old_packet']]
    verify_files(dependencies)


def verify_controller_binding(protocol, out, *, protocol_sha256):
    """Parent checks closure; fresh workers retain full pre/post file checks."""
    verify_study_binding(
        protocol, out, protocol_sha256=protocol_sha256, source_options=SOURCE_OPTIONS
    )


def require_disjoint_output(out, protected_directories, *, protected_files=()):
    """Keep fresh studies disjoint from originals before creating anything."""
    out = Path(out).resolve()
    for value in protected_directories:
        path = Path(value).resolve()
        if out.is_relative_to(path) or path.is_relative_to(out):
            raise ValueError(
                'Output overlaps original data/evidence/implementation directory: ' + str(path)
            )
    for value in protected_files:
        path = Path(value).resolve()
        if out == path or path.is_relative_to(out):
            raise ValueError('Output contains an original metadata file: ' + str(path))


def prepare(args):
    # Capture the expected identities before reading any metadata into memory;
    # never authorize an already-built plan with a later recomputed digest.
    initial_metadata = [
        pin(p)
        for p in (
            args.inventory,
            args.native8_summary,
            args.native8_manifest,
            args.native8_protocol,
        )
    ]
    inventory, summary, old, old_protocol = [load(r['path']) for r in initial_metadata]
    case_slice = getattr(args, 'case_slice', 'all')
    cases = prepare_cases(inventory, summary, old, mode=args.mode, case_slice=case_slice)
    verify_files(initial_metadata)
    if (
        initial_metadata[2]['sha256'] != old_protocol['manifest_sha256']
        or initial_metadata[3]['sha256'] != summary['protocol_sha256']
    ):
        raise ValueError('Original native8 protocol/manifest identity differs')
    out = args.output.resolve()
    if out.exists():
        raise ValueError('Fresh output directory required')
    original_metadata = []
    for digest, record in inventory['protocols'].items():
        for path, expected in (
            (record['path'], digest),
            (record['report_path'], record['report_sha256']),
        ):
            resolved = Path(path).resolve(strict=True)
            original_metadata.append(
                dict(path=str(resolved), bytes=resolved.stat().st_size, sha256=expected)
            )
    metadata_paths = [r['path'] for r in initial_metadata[1:]]
    protected = (
        [ROOT]
        + [Path(r['path']).parent for r in original_metadata]
        + [Path(p).parent for p in metadata_paths]
    )
    protected += [Path(item['path']).parent for c in cases for item in c['input_files'].values()]
    protected += [Path(p['archive']['path']).parent for p in inventory['packets']]
    protected += [Path(r['archive_path']).parent for r in summary['rows']]
    # This round's inventory may share a validation parent with a fresh study;
    # protect that file itself, not every future sibling under its parent.
    require_disjoint_output(out, set(protected), protected_files=(initial_metadata[0]['path'],))
    dependencies = {
        r['path']: dict(
            path=r['path'], bytes=Path(r['path']).stat().st_size, sha256=r['actual_sha256']
        )
        for r in inventory['trusted_decoder_dependency_audits']
        if r['verified']
    }
    if len(dependencies) != len(inventory['trusted_decoder_dependency_audits']):
        raise ValueError('Original decoder dependencies were not verified')
    binaries = {}
    for p in inventory['protocols'].values():
        for name, author in p['authors'].items():
            binaries[name] = pin(author['binary'])
    binaries['hevc'] = old_protocol['binaries']['hevc']
    if args.mode == 'byteplanes-v4':
        for key in ('plas_python', 'plas_core'):
            dependencies[old_protocol[key]['path']] = old_protocol[key]
    inputs = {}
    for c in cases:
        for item in c['input_files'].values():
            if item['path'] in inputs and inputs[item['path']] != item:
                raise ValueError('Input pins differ')
            inputs[item['path']] = item
    if len(inputs) != 47:
        raise ValueError('Expected exact47 original input files')
    verify_files(list(dependencies.values()) + list(inputs.values()))
    if args.mode == 'retained':
        verify_files([c['old_packet'] for c in cases])
    metadata = initial_metadata + original_metadata
    verify_files(metadata)
    out.mkdir(parents=True)
    sources = {}
    for name, path in source_paths(ROOT, **SOURCE_OPTIONS).items():
        target = out / 'runtime' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        sources[name] = sha(target)
        target.chmod(0o444)
    selection = dict(
        case_slice=case_slice,
        full_universe_expected_cases=839 if args.mode == 'retained' else 13,
        start=660 if case_slice == 'tail179' else 0,
        stop_exclusive=839 if args.mode == 'retained' else 13,
        policy='Validate the full original retained839 catalogue first; fixed tail recovery preserves original IDs/order and selects indices660:839'
        if case_slice == 'tail179'
        else 'Complete fixed cohort',
    )
    manifest = dict(
        schema=1,
        mode=args.mode,
        cases=cases,
        case_selection=selection,
        expected_fields_per_dataset=dict(growfields=1, cloth=6, dt4d=6),
        scope='Fresh source audit of immutable retained geometry with counted exact identity adaptation'
        if args.mode == 'retained'
        else 'Fresh current CTU16 byte-plane GPU encodes at original middle bound',
    )
    dump(out / 'manifest.json', manifest)
    with zipfile.ZipFile(out / 'measured-source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for name in sources:
            z.write(out / 'runtime' / name, name)
        z.write(out / 'manifest.json', 'manifest.json')
    protocol = dict(
        schema=1,
        mode=args.mode,
        case_selection=selection,
        measurement_root=str(out),
        original_product=str(ROOT),
        limits=limits_for(args.mode),
        input_files=list(inputs.values()),
        dependency_files=list(dependencies.values()),
        binaries=binaries,
        source_sha256=sources,
        source_zip_sha256=sha(out / 'measured-source.zip'),
        manifest_sha256=sha(out / 'manifest.json'),
        historical_metadata=metadata,
        environment=environment(),
        expected_cases=len(cases),
        no_retries=True,
        parallel_cases=1,
        numerical_threads=1,
        gpu_calls=0 if args.mode == 'retained' else 13,
        timing_scope='Adaptation time and new cold decode only; original encoding times never relabelled'
        if args.mode == 'retained'
        else 'One fresh verified encode and one separate cold source-free decode',
        quality_scope='Every packet retains its original own acceptance ceiling; native8 exploration and historical strict cap are separate',
        coordinator_policy=dict(
            parent_cpu_hard_seconds=240,
            parent_cpu_graceful_reserve_seconds=PARENT_CPU_RESERVE_SECONDS,
            per_phase='Initially pinned protocol, complete source ZIP/manifest and original/frozen source membership; full case/dependency bytes verified by each fresh worker before and after its phase',
            disk='One full case-boundary reconciliation plus initial/final; every poll inventories active phase/TMPDIR and shared cache against sealed completed bytes/entries',
            atomic_metadata_reserve='One directory entry plus at most16MiB temporary JSON bytes inside the unchanged128MiB transient byte reserve',
            allowed_worker_writers='Only the fresh trial directory/TMPDIR and result-owned cache; completed trial trees are sealed after the process group exits',
        ),
        workspace_admission='Six complete source/audit array extents plus six held old/new packet extents plus16MiB reserve; adapters additionally enforce their own workspace guards',
        plas_python=old_protocol.get('plas_python'),
        plas_core=old_protocol.get('plas_core'),
        external_cuda_versions=old_protocol.get('external_cuda_versions'),
        gpu_scope=old_protocol.get('gpu_scope'),
    )
    dump(out / 'protocol.json', protocol)
    return protocol


def execute_phase(
    out, protocol, case, index, phase, deadline, previous=None, *, protocol_sha256, disk_ledger=None
):
    tick = parent_cpu_seconds()
    verify_controller_binding(protocol, out, protocol_sha256=protocol_sha256)
    binding_cpu = parent_cpu_seconds() - tick
    ledger = disk_ledger or StudyDiskLedger(out, protocol['limits'])
    folder = out / 'trials' / f'{index:03d}-{phase}'
    ledger.begin(folder)
    folder.mkdir(parents=True)
    scratch = folder / 'scratch'
    scratch.mkdir()
    allowance = min(180.0, deadline - time.monotonic())
    if allowance <= 0:
        raise TimeoutError('Shared case deadline')
    request = dict(
        schema=1,
        case=case,
        phase=phase,
        trial_dir=str(folder),
        measurement_root=str(out),
        protocol_sha256=protocol_sha256,
        limits=protocol['limits'],
        phase_wall_seconds=allowance,
        previous=previous,
    )
    dump(folder / 'request.json', request)

    def monitor():
        if time.monotonic() >= deadline:
            raise TimeoutError('Shared case/study deadline')
        check_parent_cpu()
        ledger.total()

    failure = None
    try:
        monitor()
        execution = execute_worker(
            folder,
            root=out / 'runtime',
            worker_module='benchmarks.field_archive_refresh_worker',
            wall_seconds=allowance,
            scratch=scratch,
            monitor=monitor,
        )
        monitor()
    except (MemoryError, TimeoutError) as error:
        # execute_worker kills the complete process group before propagating.
        # Preserve any producer receipt without treating its snapshot as final.
        failure = error
        execution = dict(
            returncode=-9, timed_out=isinstance(error, TimeoutError), launch_error=None
        )
    has = (folder / 'result.json').is_file()
    row = (
        load(folder / 'result.json')
        if has
        else dict(status='failed', complete_bytes=None, error='No worker result')
    )
    row = supervise_result(
        row, returncode=execution['returncode'], timed_out=execution['timed_out'], has_result=has
    )
    if failure is not None:
        row.update(
            status='budget_failure',
            complete_bytes=None,
            error_type=type(failure).__name__,
            error=str(failure),
            resource_measurement_missing_reason='supervisor_budget_stop_final_total_unknown',
        )
    row.update(
        result_path=str(folder / 'result.json'),
        result_sha256=sha(folder / 'result.json') if has else None,
        process_returncode=execution['returncode'],
        supervisor_timeout=execution['timed_out'],
        coordinator_binding_cpu_seconds=binding_cpu,
    )
    if row['status'] == 'pass' and phase != 'decode':
        path = folder / 'archive.trc'
        if (
            not path.is_file()
            or path.stat().st_size != row['complete_bytes']
            or sha(path) != row['archive_sha256']
        ):
            row.update(status='failed', complete_bytes=None, error='Final packet identity changed')
        else:
            row['archive_path'] = str(path)
    # Full field hashes, import provenance and GPU telemetry stay in the pinned
    # result.json. Repeating them in839 aggregate rows exceeds the JSON cap.
    compact = {
        k: v
        for k, v in row.items()
        if k
        not in (
            'metrics',
            'traceback',
            'imported_sources',
            'original_decoded_fields',
            'decoded_fields',
            'gpu_telemetry',
        )
    }
    dump(folder / 'row.json', compact)
    ledger.seal(check=failure is None)
    return compact


def combine(case, formed=None, decoded=None):
    passed = bool(formed and decoded and formed['status'] == decoded['status'] == 'pass')
    if passed and formed['position_time_identity'] != decoded['position_time_identity']:
        raise ValueError('Cold final decode changed retained geometry/clock')
    q = decoded['independent_audit'] if passed else {}
    n = case['visibility']['visible_samples']
    d0 = case['initial_bbox_diagonal']
    status = (
        'pass'
        if passed
        else formed.get('status', 'incomplete')
        if formed and formed['status'] != 'pass'
        else decoded.get('status', 'incomplete')
        if decoded
        else 'incomplete'
    )
    return dict(
        case_id=case['case_id'],
        field_id=case['field_id'],
        dataset=case['dataset'],
        sample_id=case['sample_id'],
        method=case['method'],
        cohort=case['cohort'],
        original_universe_index=case.get('original_universe_index'),
        variant_id=case.get('variant_id'),
        sample_layout=case.get('sample_layout'),
        crf=case.get('crf'),
        epsilon=case['epsilon'],
        epsilon_ratio=case.get('epsilon_ratio'),
        reference_epsilon=case['reference_epsilon'],
        reference_pass=q.get('reference_pass'),
        visible_samples=n,
        initial_bbox_diagonal=d0,
        status=status,
        complete_bytes=formed['complete_bytes'] if passed else None,
        archive_sha256=formed.get('archive_sha256') if passed else None,
        archive_path=formed.get('archive_path') if passed else None,
        accepted_original_archive_sha256=case.get('old_packet', {}).get('sha256')
        if case.get('old_packet')
        else None,
        position_time_identity=decoded.get('position_time_identity') if passed else None,
        exact_original_topology=q.get('exact_original_topology') if passed else None,
        normalized_mse=(q['rms_error'] / d0) ** 2 if passed else None,
        rms_error=q.get('rms_error'),
        max_error=q.get('max_error'),
        rms_percent_D0=100 * q['rms_error'] / d0 if passed else None,
        bits_per_observed_position=8 * formed['complete_bytes'] / n if passed else None,
        adaptation_seconds=formed.get('adaptation_seconds') if formed else None,
        verified_encode_seconds=formed.get('verified_encode_seconds')
        if formed and case['cohort'] == 'byteplanes-v4-fresh'
        else None,
        sourcefree_decode_seconds=decoded.get('decode_seconds') if decoded else None,
        independent_audit=q if passed else None,
        formation=formed,
        decode=decoded,
    )


def run(args):
    limits = limits_for(args.mode)
    install_limits(False, limits=limits, parent_cpu_seconds=240)
    for name in THREADS:
        os.environ[name] = '1'
    with open('/tmp/trajectory-baseline-one-build.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = prepare(args)
        out = args.output.resolve()
        digest = sha(out / 'protocol.json')
        cases = load(out / 'manifest.json')['cases']
        os.environ['NUMBA_CACHE_DIR'] = str(out / 'cache/numba')
        started = time.monotonic()
        cpu_started = parent_cpu_seconds()
        deadline = started + limits['study_wall_seconds']
        rows = []
        ledger = StudyDiskLedger(out, limits)
        checkpoint_cpu = 0.0
        summary = dict(
            schema=1,
            status='running',
            mode=args.mode,
            case_selection=protocol.get('case_selection'),
            expected_cases=len(cases),
            rows=rows,
            protocol_sha256=digest,
            all_cases_passed=False,
            no_retries=True,
            source_inputs_binaries_unchanged=None,
            coordinator_resource_scope='Own process CPU/RSS snapshots; worker/author resources remain separate phase receipts',
            disk_measurement_scope='Tracked total immediately before atomic summary replacement; replacement bytes are then charged and one full reconciliation follows each case',
        )

        def parent_usage():
            usage = resource.getrusage(resource.RUSAGE_SELF)
            return dict(
                cpu_seconds=parent_cpu_seconds(),
                study_cpu_seconds=parent_cpu_seconds() - cpu_started,
                max_individual_process_rss_mib=usage.ru_maxrss / 1024,
                address_space_bytes=list(resource.getrlimit(resource.RLIMIT_AS)),
                cpu_limit_seconds=list(resource.getrlimit(resource.RLIMIT_CPU)),
                affinity=sorted(os.sched_getaffinity(0)),
            )

        def checkpoint(*, reconcile=True, check=True):
            nonlocal checkpoint_cpu
            tick = parent_cpu_seconds()
            if ledger.active is not None:
                ledger.seal(check=check)
            rss = [
                p['max_individual_process_rss_mib']
                for r in rows
                for p in (r['formation'], r['decode'])
                if p and p.get('max_individual_process_rss_mib') is not None
            ]
            total = ledger.total(check=check)
            summary.update(
                recorded_cases=len(rows),
                passed_cases=sum(r['status'] == 'pass' for r in rows),
                elapsed_seconds=time.monotonic() - started,
                disk_bytes=total['bytes'],
                disk_entries=total['entries'],
                maximum_measured_individual_rss_mib=max(rss, default=None),
                coordinator_resources=parent_usage(),
                coordinator_checkpoint_cpu_seconds=checkpoint_cpu,
                coordinator_disk_monitor_cpu_seconds=ledger.monitor_cpu_seconds,
                coordinator_disk_reconcile_cpu_seconds=ledger.reconcile_cpu_seconds,
                coordinator_full_disk_reconciliations=ledger.full_reconciliations,
            )
            dump(out / 'summary.json', summary)
            ledger.parent_write('summary.json')
            if reconcile:
                ledger.reconcile(check=check)
            else:
                ledger.total(check=check)
            checkpoint_cpu += parent_cpu_seconds() - tick

        def final_receipt():
            receipt = dict(
                schema=1,
                status=summary['status'],
                expected_cases=len(cases),
                recorded_cases=len(rows),
                passed_cases=sum(r['status'] == 'pass' for r in rows),
                elapsed_seconds=time.monotonic() - started,
                coordinator_resources=parent_usage(),
                checkpoint_cpu_seconds=checkpoint_cpu,
                disk_monitor_cpu_seconds=ledger.monitor_cpu_seconds,
                disk_reconcile_cpu_seconds=ledger.reconcile_cpu_seconds,
                full_disk_reconciliations=ledger.full_reconciliations,
                disk_inventory=ledger.total(check=False),
                failure=summary.get('error'),
                ledger_error=summary.get('coordinator_ledger_error'),
                measurement_scope='Final own-process snapshot before writing this receipt; no worker/author CPU is attributed to the coordinator',
            )
            dump(out / 'supervisor-final.json', receipt)
            ledger.parent_write('supervisor-final.json')
            ledger.total(check=summary['status'] == 'complete')

        def failure_receipts(error):
            # A malformed active writer may make every future inventory fail.
            # Preserve the original exception and report unknown final disk
            # totals instead of retrying the same broken ledger unguarded.
            reporting_errors = []
            ledger_error = None
            try:
                if ledger.active is not None:
                    ledger.seal(check=False)
                ledger.reconcile(check=False)
                total = ledger.total(check=False)
            except Exception as failure:
                total = None
                ledger_error = type(failure).__name__ + ': ' + str(failure)
            summary.update(
                status='failed',
                all_cases_passed=False,
                source_inputs_binaries_unchanged=None,
                error_type=type(error).__name__,
                error=str(error),
                recorded_cases=len(rows),
                passed_cases=sum(r['status'] == 'pass' for r in rows),
                elapsed_seconds=time.monotonic() - started,
                coordinator_resources=parent_usage(),
                coordinator_ledger_error=ledger_error,
                disk_inventory_known=total is not None,
                disk_bytes=total['bytes'] if total else None,
                disk_entries=total['entries'] if total else None,
                last_tracked_disk_inventory=dict(ledger.last_total),
            )
            try:
                dump(out / 'summary.json', summary)
            except Exception as failure:
                reporting_errors.append('summary: ' + type(failure).__name__ + ': ' + str(failure))
            receipt = dict(
                schema=1,
                status='failed',
                expected_cases=len(cases),
                recorded_cases=len(rows),
                passed_cases=summary['passed_cases'],
                original_failure=dict(type=type(error).__name__, message=str(error)),
                coordinator_resources=parent_usage(),
                ledger_error=ledger_error,
                disk_inventory_known=total is not None,
                disk_inventory=total,
                last_tracked_disk_inventory=dict(ledger.last_total),
                reporting_errors=reporting_errors,
                measurement_scope='Best-effort abort snapshot; unknown final disk totals are not accepted or inferred from last tracked bytes',
            )
            try:
                dump(out / 'supervisor-final.json', receipt)
            except Exception as failure:
                reporting_errors.append(
                    'final receipt: ' + type(failure).__name__ + ': ' + str(failure)
                )
            if reporting_errors:
                print(
                    __import__('json').dumps(
                        dict(coordinator_failure_reporting_errors=reporting_errors)
                    ),
                    file=__import__('sys').stderr,
                    flush=True,
                )

        checkpoint(reconcile=False)
        try:
            for index, case in enumerate(cases):
                check_parent_cpu()
                if time.monotonic() >= deadline:
                    raise TimeoutError('Whole study deadline')
                case_deadline = min(deadline, time.monotonic() + 180.0)
                formed = execute_phase(
                    out,
                    protocol,
                    case,
                    index,
                    'adapt' if args.mode == 'retained' else 'encode',
                    case_deadline,
                    protocol_sha256=digest,
                    disk_ledger=ledger,
                )
                decoded = (
                    execute_phase(
                        out,
                        protocol,
                        case,
                        index,
                        'decode',
                        case_deadline,
                        formed,
                        protocol_sha256=digest,
                        disk_ledger=ledger,
                    )
                    if formed['status'] == 'pass'
                    else None
                )
                rows.append(combine(case, formed, decoded))
                checkpoint()
                print(
                    __import__('json').dumps(
                        dict(
                            completed_cases=len(rows),
                            expected_cases=len(cases),
                            case_id=case['case_id'],
                            status=rows[-1]['status'],
                            coordinator_cpu_seconds=parent_cpu_seconds(),
                            coordinator_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                            / 1024,
                        )
                    ),
                    flush=True,
                )
                if formed.get('error') == 'No worker result':
                    raise ValueError('Worker infrastructure failure')
            check_parent_cpu()
            verify_binding(protocol, out, protocol_sha256=digest)
            verify_files(protocol['input_files'] + protocol['historical_metadata'])
            if args.mode == 'retained':
                verify_files([c['old_packet'] for c in cases])
            if time.monotonic() >= deadline:
                raise TimeoutError('Whole study final acceptance deadline')
            ledger.total()
            summary.update(
                status='complete',
                all_cases_passed=all(r['status'] == 'pass' for r in rows),
                source_inputs_binaries_unchanged=True,
            )
            checkpoint(reconcile=False)
            ledger.reconcile()
            final_receipt()
        except BaseException as error:
            failure_receipts(error)
            raise
        return {
            k: summary[k] for k in ('status', 'recorded_cases', 'passed_cases', 'elapsed_seconds')
        }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('preflight', 'run'))
    p.add_argument('--mode', choices=MODES, default='retained')
    p.add_argument(
        '--case-slice',
        choices=CASE_SLICES,
        default='all',
        help='Default full839 retained cohort, or explicit fixed recovery tail179 after validated full-universe construction',
    )
    for name in ('inventory', 'native8-summary', 'native8-manifest', 'native8-protocol', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args(argv)
    result = (
        dict(
            status='pass',
            mode=args.mode,
            case_slice=args.case_slice,
            cases=len(
                prepare_cases(
                    load(args.inventory),
                    load(args.native8_summary),
                    load(args.native8_manifest),
                    mode=args.mode,
                    case_slice=args.case_slice,
                )
            ),
            numerical_imports=False,
        )
        if args.command == 'preflight'
        else run(args)
    )
    print(__import__('json').dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()

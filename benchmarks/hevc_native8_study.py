"""Frozen native8 PLAS/video study on the original thirteen trajectory fields.

The exploration contract retains every valid archive under a deliberately loose
finite error ceiling; passing the earlier application ceilings is reported
separately. This controller imports no numerical implementations.
"""
from __future__ import annotations
import argparse
import copy
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import stat
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CRFS = (None, 0, 8, 16, 24, 32)
LAYOUTS = ('gray', 'rgb')
THREADS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'OMP_THREAD_LIMIT', 'BLIS_NUM_THREADS')
LIMITS = dict(one_cpu=True, parent_soft_address_space_bytes=256 << 20,
    parent_hard_address_space_bytes=8 << 30, worker_soft_address_space_bytes=768 << 20,
    worker_hard_address_space_bytes=8 << 30, author_child_address_space_bytes=768 << 20,
    gpu_helper_hard_address_space_bytes=8 << 30, gpu_torch_allocator_bytes=512 << 20,
    max_work_bytes=256 << 20, trial_cpu_upper_bound_seconds=180, trial_wall_seconds=180,
    case_wall_seconds=180, study_wall_seconds=3600, study_disk_cap_bytes=2 << 30,
    transient_disk_reserve_bytes=128 << 20)
MAX_JSON = 16 << 20


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''): value.update(block)
    return value.hexdigest()


def load(path):
    path = Path(path)
    if not 0 < path.stat().st_size <= MAX_JSON: raise MemoryError('Metadata exceeds16MiB')
    return json.loads(path.read_bytes())


def dump(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()
    if len(raw) > MAX_JSON: raise MemoryError('Metadata exceeds16MiB')
    path = Path(path); temporary = path.with_name(path.name+'.tmp')
    temporary.write_bytes(raw); temporary.replace(path)


def pin(path):
    p = Path(path).resolve(strict=True)
    if not p.is_file() or not 0 < p.stat().st_size <= 256 << 20: raise ValueError('Pinned file extent exceeds256MiB')
    return dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p))


def verify_files(records):
    for r in records:
        p = Path(r['path'])
        if not p.is_file() or p.stat().st_size != r['bytes'] or sha(p) != r['sha256']:
            raise ValueError('Pinned file changed: '+str(p))


def prepare_cases(old):
    fields = {}
    for c in old['cases']:
        key = c['dataset'], c['sample_id']
        if key not in fields: fields[key] = c
        elif c['input_files'] != fields[key]['input_files']:
            raise ValueError('Prior settings disagree on original field identity')
    if {d: sum(k[0] == d for k in fields) for d in ('growfields', 'cloth', 'dt4d')} != dict(growfields=1, cloth=6, dt4d=6):
        raise ValueError('Expected original1/6/6 fields')
    cases = []
    for layout in LAYOUTS:
        for crf in CRFS:
            variant = 'native8-'+layout+'-'+('lossless' if crf is None else 'crf'+str(crf))
            for field in fields.values():
                c = copy.deepcopy(field)
                c.update(case_id=variant+'-'+field['dataset']+'-'+field['sample_id'], variant_id=variant,
                    bit_depth=8, sample_layout=layout, crf=crf, lossless=crf is None,
                    original_max_error_ceiling=field['epsilon'], ordering='plas-cuda',
                    exploration_epsilon_formula='8*sqrt(3)*(max_abs_original_visible_XYZ+1)',
                    acceptance_scope='Finite loose exploration bound, exact original observations/identity; earlier max-error ceiling reported separately')
                # The worker computes the declared formula before encoding; no
                # new epsilon is chosen in response to an observed fit/error.
                del c['epsilon']
                cases.append(c)
    validate_cases(cases)
    return cases


def validate_cases(cases):
    if len(cases) != 156 or len({c['case_id'] for c in cases}) != 156: raise ValueError('Expected156 unique cases')
    for layout in LAYOUTS:
        for crf in CRFS:
            rows = [r for r in cases if r['sample_layout'] == layout and r['crf'] == crf]
            if {d: sum(r['dataset'] == d for r in rows) for d in ('growfields', 'cloth', 'dt4d')} != dict(growfields=1, cloth=6, dt4d=6):
                raise ValueError('Each setting must preserve all thirteen fields')
            for r in rows:
                target = 2. if r['dataset'] == 'growfields' else .001*r['initial_bbox_diagonal']
                if (r['bit_depth'] != 8 or r['ordering'] != 'plas-cuda' or r['original_max_error_ceiling'] != target
                        or r['lossless'] != (crf is None)):
                    raise ValueError('Fixed bit-depth/backend/application ceiling differs')


def exploration_epsilon(peak):
    if isinstance(peak, bool) or not isinstance(peak, (int, float)) or not math.isfinite(peak) or peak < 0:
        raise ValueError('Finite nonnegative source peak required')
    value = 8*math.sqrt(3)*(peak+1)
    if not math.isfinite(value): raise ValueError('Exploration bound arithmetic range exhausted')
    return value


def disk_bytes(root):
    total = count = 0
    root = Path(root)
    if root.is_symlink(): raise ValueError('Study paths cannot contain symlinks')
    def vanished(error):
        # Worker TemporaryDirectories may disappear between walk/scandir calls.
        # Permission, I/O and all other failures must remain visible.
        if not isinstance(error, FileNotFoundError): raise error
    for folder, directories, files in os.walk(root, topdown=True, followlinks=False, onerror=vanished):
        count += len(directories)+len(files)
        if count > 12000: raise MemoryError('Study file inventory exceeds cap')
        for name in directories:
            path = Path(folder)/name
            try:
                if path.is_symlink(): raise ValueError('Study paths cannot contain symlinks')
            except FileNotFoundError: pass
        for name in files:
            try:
                info = (Path(folder)/name).lstat()
                if stat.S_ISLNK(info.st_mode): raise ValueError('Study paths cannot contain symlinks')
                if stat.S_ISREG(info.st_mode): total += info.st_size
            except FileNotFoundError: pass
    return total


def environment():
    packages = {}
    for name in ('numpy', 'scipy', 'numba', 'zstandard', 'threadpoolctl'):
        d = importlib.metadata.distribution(name)
        packages[name] = dict(version=d.version, metadata=pin(Path(d._path)/'METADATA'))
    return dict(python=sys.version, executable=pin(sys.executable), platform=platform.platform(), distributions=packages)


def verify_binding(protocol, root, case=None, *, protocol_sha256):
    root = Path(root)
    if sha(root/'protocol.json') != protocol_sha256:
        raise ValueError('Initially pinned protocol identity changed')
    for name, key in [('manifest.json','manifest_sha256'), ('measured-source.zip','source_zip_sha256')]:
        if sha(root/name) != protocol[key]: raise ValueError('Frozen study metadata/source snapshot changed')
    for name, digest in protocol['source_sha256'].items():
        if sha(root/'runtime'/name) != digest or sha(Path(protocol['original_product'])/name) != digest:
            raise ValueError('Frozen or original runtime changed: '+name)
    verify_files(case['input_files'].values() if case else protocol['input_files'])
    verify_files([protocol['old_manifest'], protocol['old_protocol'], protocol['plas_python'], protocol['plas_core'],
                  protocol['binaries']['hevc'], protocol['environment']['executable']])
    verify_files([r['metadata'] for r in protocol['environment']['distributions'].values()])


def prepare(args):
    out, product = args.output.resolve(), ROOT
    if out.exists(): raise FileExistsError('Fresh study output required')
    if out == product or out.is_relative_to(product) or product.is_relative_to(out):
        raise ValueError('Study output must be disjoint from product sources')
    old_manifest = pin(args.old_manifest); old_protocol = pin(args.old_protocol or args.old_manifest.parent/'protocol.json')
    if out.is_relative_to(Path(old_manifest['path']).parent) or out.is_relative_to(Path(old_protocol['path']).parent):
        raise ValueError('New results cannot be written inside the preserved old study')
    old = load(old_manifest['path']); prior = load(old_protocol['path'])
    if prior['manifest_sha256'] != old_manifest['sha256'] or prior['manifest'] != old:
        raise ValueError('Prior immutable manifest/protocol binding differs')
    cases = prepare_cases(old)
    inputs = {r['path']: r for c in cases for r in c['input_files'].values()}
    verify_files(inputs.values())
    for path in [r['path'] for r in inputs.values()]:
        original = Path(path).resolve()
        if out == original or out.is_relative_to(original.parent) or original.is_relative_to(out):
            raise ValueError('Output must be disjoint from every original field folder')
    ffmpeg, python, core = pin(args.ffmpeg), pin(args.plas_python), pin(prior['plas_core']['path'])
    if ffmpeg['sha256'] != prior['binaries']['hevc']['sha256'] or python['sha256'] != prior['plas_python']['sha256'] or core['sha256'] != prior['plas_core']['sha256']:
        raise ValueError('Prior trusted FFmpeg/CUDA Python/PLAS core identity differs')
    if not os.access(ffmpeg['path'], os.X_OK) or not os.access(python['path'], os.X_OK): raise ValueError('Trusted executable required')
    paths = [p for name in ('trajectory_common','trajectory_codec','trajectory_agent') for p in (product/name).rglob('*.py')]
    paths += [product/'benchmarks'/n for n in ('__init__.py','hevc_native8_study.py','hevc_native8_worker.py')]
    paths += [p for p in (product/'LICENSES').rglob('*') if p.is_file()]
    if not 3 <= len(paths) <= 180 or sum(p.stat().st_size for p in paths) > 16 << 20:
        raise MemoryError('Source inventory exceeds finite scope')
    out.mkdir(parents=True); sources = {}
    for path in sorted(paths):
        name = path.relative_to(product).as_posix(); target = out/'runtime'/name
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
        sources[name] = sha(target); target.chmod(0o444)
    manifest = dict(schema=1, cases=cases, expected_fields_per_dataset=dict(growfields=1,cloth=6,dt4d=6),
        purpose='Native8 gray/RGB PLAS HEVC rates under explicit exploration loss; old maximum-error admission separate',
        variants=[dict(sample_layout=l,crf=c) for l in LAYOUTS for c in CRFS])
    dump(out/'manifest.json', manifest)
    with zipfile.ZipFile(out/'measured-source.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for name in sources: z.write(out/'runtime'/name, name)
        z.write(out/'manifest.json','manifest.json')
    protocol = dict(schema=1, original_product=str(product), measurement_root=str(out), limits=LIMITS,
        old_manifest=old_manifest, old_protocol=old_protocol, input_files=list(inputs.values()),
        manifest_sha256=sha(out/'manifest.json'), source_sha256=sources, source_zip_sha256=sha(out/'measured-source.zip'),
        binaries=dict(hevc=ffmpeg), plas_python=python, plas_core=core,
        external_cuda_versions=prior['external_cuda_versions'], environment=environment(),
        expected_cases=156, encode_repetitions=1, decode_repetitions=1, warmups=0, no_retries=True,
        exploration_scope='Source-only finite formula; independent of observed errors, layout, CRF or encoding outcome',
        rate_scope='Complete native8 archives including exact anchors, map, clock, visibility, identities/labels and topology',
        gpu_scope='512MiB PyTorch allocator only; driver/context excluded; serial8GiB-address-space helper')
    dump(out/'protocol.json', protocol)
    return protocol


def execute_phase(out, protocol, case, index, phase, deadline, encode=None, *, protocol_sha256):
    from trajectory_common.experiment_runtime import execute_worker, supervise_result
    verify_binding(protocol, out, case, protocol_sha256=protocol_sha256)
    folder = out/'trials'/f'{index:03d}-{case["case_id"]}-{phase}'
    folder.mkdir(parents=True); scratch = folder/'scratch'; scratch.mkdir()
    allowance = min(180., max(.001, deadline-time.monotonic()))
    request = dict(schema=1, case=case, phase=phase, trial_dir=str(folder), measurement_root=str(out),
        protocol_sha256=protocol_sha256, limits=protocol['limits'], phase_wall_seconds=allowance)
    if encode:
        request.update(archive_path=encode['archive_path'], archive_sha256=encode['archive_sha256'],
                       encode_decoded_sha256=encode['decoded_sha256'])
    dump(folder/'request.json', request)
    def monitor():
        if time.monotonic() >= deadline: raise TimeoutError('Shared case/study wall allowance exhausted')
        if disk_bytes(out)+LIMITS['transient_disk_reserve_bytes'] > LIMITS['study_disk_cap_bytes']:
            raise MemoryError('Study disk cap including transient reserve')
    monitor(); started = time.monotonic()
    execution = execute_worker(folder, root=out/'runtime', worker_module='benchmarks.hevc_native8_worker',
        wall_seconds=allowance, scratch=scratch, monitor=monitor)
    monitor()
    has = (folder/'result.json').is_file()
    row = load(folder/'result.json') if has else dict(status='failed', complete_bytes=None,
        error='No worker result', resource_measurement_missing_reason='worker_exited_without_final_result')
    row = supervise_result(row, returncode=execution['returncode'], timed_out=execution['timed_out'], has_result=has)
    row.update(case_id=case['case_id'], phase=phase, process_returncode=execution['returncode'],
               supervisor_timeout=execution['timed_out'], process_wall_seconds=time.monotonic()-started,
               result_path=str(folder/'result.json'), result_sha256=sha(folder/'result.json') if has else None)
    if row['status'] == 'pass' and phase == 'encode':
        packet = folder/'archive.trc'
        if not packet.is_file() or packet.stat().st_size != row['complete_bytes'] or sha(packet) != row['archive_sha256']:
            row.update(status='failed', complete_bytes=None, error='Accepted archive identity differs')
        else: row['archive_path'] = str(packet)
    # Full metrics and command receipts remain in the final immutable worker
    # result; coordinator rows retain a compact reference rather than copies.
    compact = {k:v for k,v in row.items() if k not in ('metrics','traceback','imported_sources')}
    dump(folder/'row.json', compact)
    return compact


def combine(case, encode=None, decode=None):
    passed = bool(encode and decode and encode['status'] == decode['status'] == 'pass')
    if passed and encode['decoded_sha256'] != decode['decoded_sha256']:
        raise ValueError('Independent decode differs from accepted encoder witness')
    quality = decode['independent_audit'] if passed else {}
    n, d0 = case['visibility']['visible_samples'], case['initial_bbox_diagonal']
    row = dict(case_id=case['case_id'], field_id=case['field_id'], dataset=case['dataset'],
        sample_id=case['sample_id'], variant_id=case['variant_id'], bit_depth=8,
        layout=case['sample_layout'], sample_layout=case['sample_layout'], crf=case['crf'], lossless=case['lossless'],
        visible_samples=n, initial_bbox_diagonal=d0, reference_epsilon=case['original_max_error_ceiling'],
        status='pass' if passed else encode.get('status','incomplete') if encode and encode['status'] != 'pass'
            else decode.get('status','incomplete') if decode else 'incomplete',
        complete_bytes=encode['complete_bytes'] if passed else None,
        archive_sha256=encode.get('archive_sha256') if passed else None,
        archive_path=encode.get('archive_path') if passed else None,
        decoded_sha256=decode.get('decoded_sha256') if passed else None,
        rms_error=quality.get('rms_error'), max_error=quality.get('max_error'),
        reference_pass=quality.get('max_error', math.inf) <= case['original_max_error_ceiling'] if passed else None,
        exploration_epsilon=encode.get('exploration_epsilon') if encode else None,
        verified_encode_seconds=encode.get('verified_encode_seconds') if passed else None,
        sourcefree_decode_seconds=decode.get('decode_seconds') if passed else None,
        normalized_mse=(quality['rms_error']/d0)**2 if passed else None,
        rms_percent_D0=100*quality['rms_error']/d0 if passed else None,
        bits_per_observed_position=8*encode['complete_bytes']/n if passed else None,
        gpu_telemetry=encode.get('gpu_telemetry') if encode else None,
        independent_audit=quality if passed else None, encode=encode, decode=decode)
    return row


def run(args):
    from trajectory_common.experiment_runtime import install_limits
    install_limits(False, limits=LIMITS, parent_cpu_seconds=180)
    for name in THREADS: os.environ[name] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    lock = open('/tmp/trajectory-baseline-one-build.lock','a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    protocol = prepare(args); out = args.output.resolve()
    # This digest is fixed once for the complete run. Later requests must never
    # refresh it from disk and thereby bless an edited protocol.
    protocol_sha256 = sha(out/'protocol.json')
    manifest = load(out/'manifest.json'); validate_cases(manifest['cases'])
    started = time.monotonic(); deadline = started+LIMITS['study_wall_seconds']; rows = []
    summary = dict(schema=1, status='running', protocol_sha256=protocol_sha256,
        expected_cases=156, expected_fields_per_dataset=manifest['expected_fields_per_dataset'], rows=rows,
        all_cases_passed=False, no_retries=True)
    def checkpoint():
        phases = [p for row in rows for p in (row['encode'],row['decode']) if p]
        rss = [p['max_individual_process_rss_mib'] for p in phases if p.get('max_individual_process_rss_mib') is not None]
        summary.update(recorded_cases=len(rows), passed_cases=sum(r['status']=='pass' for r in rows),
            elapsed_seconds=time.monotonic()-started, disk_bytes=disk_bytes(out),
            maximum_measured_individual_rss_mib=max(rss, default=None))
        dump(out/'summary.json', summary)
    checkpoint()
    try:
        for index, case in enumerate(manifest['cases']):
            if time.monotonic() >= deadline: raise TimeoutError('Whole study wall budget')
            if disk_bytes(out)+LIMITS['transient_disk_reserve_bytes'] > LIMITS['study_disk_cap_bytes']:
                raise MemoryError('Whole study disk admission cap')
            verify_binding(protocol,out,case,protocol_sha256=protocol_sha256)
            case_deadline = min(deadline,time.monotonic()+LIMITS['case_wall_seconds'])
            encode = execute_phase(out,protocol,case,index,'encode',case_deadline,protocol_sha256=protocol_sha256)
            decode = None
            if encode['status'] == 'pass' and time.monotonic() < case_deadline:
                decode = execute_phase(out,protocol,case,index,'decode',case_deadline,encode,protocol_sha256=protocol_sha256)
            rows.append(combine(case,encode,decode)); checkpoint()
            dump(out/'progress.json', dict(status='running',completed_cases=len(rows),expected_cases=156,
                passed_cases=summary['passed_cases'],elapsed_seconds=summary['elapsed_seconds'],
                last={key:rows[-1][key] for key in ('case_id','status','complete_bytes','rms_error','max_error','reference_pass')}))
            print(json.dumps(dict(completed_cases=len(rows),expected_cases=156,case_id=case['case_id'],
                status=rows[-1]['status'],complete_bytes=rows[-1]['complete_bytes'])),flush=True)
            if encode.get('error_type') == 'ImportError' or (encode.get('error') == 'No worker result'):
                raise ValueError('Infrastructure failure before an accepted codec result')
        verify_binding(protocol,out,protocol_sha256=protocol_sha256)
        if time.monotonic() >= deadline: raise TimeoutError('Whole study deadline before final acceptance')
        if disk_bytes(out)+LIMITS['transient_disk_reserve_bytes'] > LIMITS['study_disk_cap_bytes']:
            raise MemoryError('Final study disk cap')
        summary.update(status='complete',source_inputs_binaries_unchanged=True,
            all_cases_passed=all(r['status']=='pass' for r in rows),
            coordinator_numerical_imports=any(n in sys.modules for n in ('numpy','scipy','numba','torch','zstandard')))
    except BaseException as error:
        summary.update(status='failed',error_type=type(error).__name__,error=str(error),
                       source_inputs_binaries_unchanged=None,
                       final_binding_verification='Unknown after interrupted/failing study; immutable raw inputs not modified by this workflow')
        checkpoint(); raise
    checkpoint()
    dump(out/'progress.json',{k:summary[k] for k in ('status','recorded_cases','passed_cases','elapsed_seconds')})
    return {k:summary[k] for k in ('status','recorded_cases','passed_cases','elapsed_seconds')}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('run','preflight'))
    p.add_argument('--old-manifest',type=Path,required=True); p.add_argument('--old-protocol',type=Path)
    p.add_argument('--output',type=Path,required=True); p.add_argument('--ffmpeg',type=Path,required=True)
    p.add_argument('--plas-python',type=Path,required=True)
    args = p.parse_args(argv)
    if args.command == 'preflight':
        manifest = load(args.old_manifest); cases=prepare_cases(manifest)
        result=dict(status='pass',cases=len(cases),numerical_imports=False,codec_calls=0)
    else: result=run(args)
    print(json.dumps(result,sort_keys=True))


if __name__ == '__main__': main()

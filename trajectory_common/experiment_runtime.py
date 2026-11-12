"""Neutral bounded experiment execution, provenance helpers and result records.

Study-specific datasets, candidate lists, calibration rules and archive formats
stay in their study modules. Importing this module uses only the standard library.
"""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
from trajectory_common.contracts import MESH_CONTRACT, attach_trial_result

DEFAULT_LIMITS = dict(
    one_cpu=True,
    parent_soft_address_space_bytes=512 << 20,
    worker_soft_address_space_bytes=512 << 20,
    worker_hard_address_space_bytes=1024 << 20,
    author_child_address_space_bytes=1024 << 20,
    concurrent_effective_address_space_bytes=2 << 30,
    trial_wall_seconds=90,
    trial_cpu_upper_bound_seconds=90,
    study_wall_seconds=3600,
    study_disk_cap_bytes=768 << 20,
    trial_disk_reserve_bytes=272 << 20,
    max_work_bytes=256 << 20,
)
REFERENCE_LIMITS = dict(
    DEFAULT_LIMITS,
    worker_soft_address_space_bytes=768 << 20,
    worker_hard_address_space_bytes=768 << 20,
    author_child_address_space_bytes=768 << 20,
)
LOCK = Path('/tmp/trajectory-baseline-one-build.lock')


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def identity(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    ).hexdigest()


def dump(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


# Numerical-library thread variables pinned to one before any numerical import.
THREAD_ENVIRONMENT = (
    'OPENBLAS_NUM_THREADS',
    'OMP_NUM_THREADS',
    'MKL_NUM_THREADS',
    'NUMBA_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'OMP_THREAD_LIMIT',
)


def install_limits(worker=False, *, limits=None, parent_cpu_seconds=180):
    p = DEFAULT_LIMITS if limits is None else limits
    from trajectory_common.reference_runtime import configure_reference_child_limits

    configure_reference_child_limits(
        p['author_child_address_space_bytes'],
        gpu_helper_bytes=p.get('gpu_helper_hard_address_space_bytes'),
    )
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    # A supervisor must retain enough hard-limit headroom for an explicitly
    # configured larger child. Its own soft cap remains small. Existing callers
    # keep the 2 GiB supervisor default; inherited hard caps are never raised.
    requested = (
        p['worker_hard_address_space_bytes']
        if worker
        else p.get('parent_hard_address_space_bytes', 2 << 30)
    )
    old = resource.getrlimit(resource.RLIMIT_AS)[1]
    hard = requested if old == resource.RLIM_INFINITY else min(requested, old)
    soft = p['worker_soft_address_space_bytes'] if worker else p['parent_soft_address_space_bytes']
    resource.setrlimit(resource.RLIMIT_AS, (min(soft, hard), hard))
    requested = p['trial_cpu_upper_bound_seconds'] if worker else parent_cpu_seconds
    old = resource.getrlimit(resource.RLIMIT_CPU)[1]
    cpu = requested if old == resource.RLIM_INFINITY else min(requested, old)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    for name in THREAD_ENVIRONMENT:
        os.environ[name] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def source_files(root):
    """All neutral infrastructure participates in new measurement identities."""
    return sorted((Path(root) / 'trajectory_common').glob('*.py'))


def worker_usage():
    own, child = (
        resource.getrusage(resource.RUSAGE_SELF),
        resource.getrusage(resource.RUSAGE_CHILDREN),
    )
    return dict(
        cpu_seconds=own.ru_utime + own.ru_stime + child.ru_utime + child.ru_stime,
        max_individual_process_rss_mib=max(own.ru_maxrss, child.ru_maxrss) / 1024,
    )


def record_worker_result(row, *, contract_id=MESH_CONTRACT, phase='trial', origin='adapter-worker'):
    """Call only inside the one-trial worker; never fill CPU from a coordinator."""
    row = dict(row)
    for key, value in worker_usage().items():
        row.setdefault(key, value)
    return attach_trial_result(row, contract_id=contract_id, origin=origin, phase=phase)


def execute_worker(folder, *, root, worker_module, wall_seconds, scratch=None, monitor=None):
    """One worker process group; optional bounded monitor shares its deadline.

    Monitor exceptions kill the complete worker group before propagating.
    Existing callers without a monitor retain the single blocking wait.
    """
    folder = Path(folder)
    env = dict(os.environ)
    if scratch is not None:
        env['TMPDIR'] = str(scratch)
    process = None
    timed_out = False
    launch_error = None
    with (folder / 'process.log').open('w') as log:
        try:
            process = subprocess.Popen(
                [sys.executable, '-m', worker_module, '--worker', str(folder / 'request.json')],
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            if monitor is None:
                process.wait(timeout=wall_seconds)
            else:
                deadline = time.monotonic() + wall_seconds
                while process.poll() is None:
                    monitor()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(process.args, wall_seconds)
                    try:
                        process.wait(timeout=min(0.1, remaining))
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= deadline:
                            raise
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        except OSError as error:
            if monitor is not None and process is not None:
                raise
            launch_error = error
        finally:
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                if process.poll() is None:
                    process.wait()
    return dict(
        returncode=process.returncode if process is not None else None,
        timed_out=timed_out,
        launch_error=launch_error,
    )


def supervise_result(
    row, *, returncode, timed_out, has_result, nonzero_result_error='Nonzero worker exit'
):
    """Keep producer snapshots separate from unknown abnormal-exit totals."""
    row = dict(row)
    abnormal = has_result and (
        timed_out
        or isinstance(returncode, int)
        and returncode < 0
        or bool(returncode)
        and row.get('status') == 'pass'
    )
    if abnormal:
        row.setdefault('worker_reported_status', row.get('status'))
        row.setdefault('worker_reported_complete_bytes', row.get('complete_bytes'))
        for key in ('cpu_seconds', 'max_individual_process_rss_mib', 'max_process_rss_mib'):
            if key in row:
                row.setdefault('worker_reported_' + key, row[key])
                row[key] = None
        row['worker_reported_resource_scope'] = (
            'producer measurements recorded before supervisor observed abnormal outcome; not final trial totals'
        )
        row['resource_measurement_missing_reason'] = (
            'final_total_unknown_after_supervisor_timeout'
            if timed_out
            else 'final_total_unknown_after_abnormal_worker_exit'
        )
    if timed_out:
        row.update(status='budget_failure', complete_bytes=None, supervisor_timeout=True)
        row.setdefault('error_type', 'TimeoutError')
        row.setdefault('error', 'Worker exceeded trial wall deadline')
    elif returncode and row.get('status') == 'pass':
        row.update(status='failed', complete_bytes=None, error=nonzero_result_error)
    return row


def run_trial(
    out,
    index,
    method,
    profile,
    sample,
    ratio,
    entry,
    sources,
    *,
    root,
    worker_module,
    limits=None,
    contract_id=MESH_CONTRACT,
    missing_result_error='Process exit {returncode}',
    nonzero_result_error='Nonzero worker exit',
):
    """Execute exactly one requested trial and kill its entire worker group.

    The parent's wall measurement is authoritative; worker-reported CPU/RSS are
    optional and never filled with coordinator totals. Legacy row keys remain.
    """
    p = DEFAULT_LIMITS if limits is None else limits
    name = f'{index:03d}-{method}-{sample["id"]}-{ratio:g}-{profile}'
    folder = Path(out) / 'trials' / name
    folder.mkdir(parents=True)
    q = dict(
        entry,
        method=method,
        profile=profile,
        sample=sample,
        epsilon_ratio=ratio,
        epsilon=ratio * sample['initial_bbox_diagonal'],
        trial_dir=str(folder),
        source_sha256=sources,
    )
    dump(folder / 'request.json', q)
    scratch = folder / 'scratch'
    scratch.mkdir()
    started = time.monotonic()
    execution = execute_worker(
        folder,
        root=root,
        worker_module=worker_module,
        wall_seconds=p['trial_wall_seconds'],
        scratch=scratch,
    )
    code, timed_out, launch_error = (
        execution['returncode'],
        execution['timed_out'],
        execution['launch_error'],
    )
    result_path = folder / 'result.json'
    if result_path.exists():
        row = json.loads(result_path.read_text())
    elif launch_error is not None:
        row = dict(
            status='failed',
            complete_bytes=None,
            error_type=type(launch_error).__name__,
            error=str(launch_error),
            resource_measurement_missing_reason='worker_not_started',
        )
    else:
        row = dict(
            status='budget_failure',
            complete_bytes=None,
            error=missing_result_error.format(returncode=code),
            resource_measurement_missing_reason='worker_exited_without_result',
        )
    row = supervise_result(
        row,
        returncode=code,
        timed_out=timed_out,
        has_result=result_path.exists(),
        nonzero_result_error=nonzero_result_error,
    )
    row.update(
        method=method,
        profile=profile,
        sample_id=sample['id'],
        split=sample['split'],
        epsilon_ratio=ratio,
        epsilon=q['epsilon'],
        trial_id=name,
        process_returncode=code,
        process_wall_seconds=time.monotonic() - started,
    )
    if timed_out:
        row['supervisor_timeout'] = True
    row = attach_trial_result(
        row,
        contract_id=contract_id,
        origin='process-supervisor' if timed_out or not result_path.exists() else 'adapter-worker',
        phase='launch' if launch_error is not None else 'trial',
    )
    dump(folder / 'row.json', row)
    return row

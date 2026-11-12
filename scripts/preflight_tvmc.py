#!/usr/bin/env python3
"""Inspect a local official TVMC checkout and optionally attempt bounded entry points.

No packages, models or SDKs are installed or downloaded. This is a dependency
preflight, not a TVMC encode/decode benchmark. Run author code only after reviewing
its license and checking that your use is permitted. Keep upstream code separate
from this repository. Outputs never imply a compression ratio.
"""

from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, resource, shlex, shutil, signal, subprocess, sys, time
from pathlib import Path

PAPER = 'https://doi.org/10.1145/3712676.3714440'
REPOSITORY = 'https://github.com/SINRG-Lab/TVMC'
PIN = '9f4c3f3e2058381ca1609dd2ff4fefb89e387bef'
MODULES = ('numpy', 'scipy', 'sklearn', 'open3d', 'trimesh')
TOOLS = ('dotnet', 'mono', 'mcs', 'csc', 'draco_encoder', 'draco_decoder', 'cmake', 'g++')
EXPECTED = (
    'README.md',
    'LICENSE.md',
    'arap-volume-tracking/Client/Client.csproj',
    'arap-volume-tracking/Framework/Framework.csproj',
    'tvm-editing/TVMEditor.Test/TVMEditor.Test.csproj',
    'tvm-editing/TVMEditor/TVMEditor.csproj',
    'TVMC/get_reference_center.py',
    'TVMC/get_displacements.py',
    'TVMC/evaluation.py',
)


def _identity(path):
    return dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _run(argv, cwd, output, name, cpu_seconds, wall_seconds):
    # A shell records a real exit status even when the requested executable is
    # missing. All arguments are shell-quoted; no shell startup files are read.
    command = 'exec ' + shlex.join([str(v) for v in argv])

    def child_limits():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        resource.setrlimit(resource.RLIMIT_FSIZE, (2 << 20, 2 << 20))

    t = time.monotonic()
    p = subprocess.Popen(
        ['bash', '--noprofile', '--norc', '-c', command],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=child_limits,
    )
    try:
        out, err = p.communicate(timeout=wall_seconds)
        status = 'entry_point_ready' if p.returncode == 0 else 'entry_point_failed'
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        status = 'wall_budget_failure'
    (output / (name + '.stdout.log')).write_text(out)
    (output / (name + '.stderr.log')).write_text(err)
    return dict(
        name=name,
        argv=[str(v) for v in argv],
        cwd=str(cwd),
        status=status,
        returncode=p.returncode,
        seconds=time.monotonic() - t,
        stderr_tail=err[-1200:],
        stdout_sha256=hashlib.sha256(out.encode()).hexdigest(),
        stderr_sha256=hashlib.sha256(err.encode()).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--attempt-entry-points', action='store_true')
    p.add_argument('--cpu-seconds', type=int, default=90)
    p.add_argument('--wall-seconds', type=float, default=120)
    a = p.parse_args()
    if not 1 <= a.cpu_seconds <= 600 or not 1 <= a.wall_seconds <= 900:
        p.error('CPU/wall caps must be within 600/900 seconds')
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (max(100, a.cpu_seconds), max(100, a.cpu_seconds)))
    for key in (
        'OPENBLAS_NUM_THREADS',
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
        'LOKY_MAX_CPU_COUNT',
        'DOTNET_PROCESSOR_COUNT',
    ):
        os.environ[key] = '1'
    source = a.source_root.resolve(strict=True)
    out = a.output_dir.absolute()
    if out.exists() or out.is_symlink():
        p.error('Output directory must be new')
    out.mkdir(parents=True)
    inventory = dict(
        python=sys.version,
        executables={n: shutil.which(n) for n in TOOLS},
        python_modules={n: bool(importlib.util.find_spec(n)) for n in MODULES},
    )
    identities = {n: _identity(source / n) for n in EXPECTED if (source / n).is_file()}
    missing = [n for n in EXPECTED if n not in identities]
    attempts = []
    if a.attempt_entry_points:
        commands = [
            (
                'tracking-build',
                ['dotnet', 'build', '-c', 'release', '--no-restore'],
                source / 'arap-volume-tracking',
            ),
            (
                'editor-build',
                [
                    'dotnet',
                    'build',
                    'TVMEditor.sln',
                    '--configuration',
                    'Release',
                    '--no-incremental',
                    '--no-restore',
                ],
                source / 'tvm-editing',
            ),
            (
                'reference-help',
                [sys.executable, str(source / 'TVMC/get_reference_center.py'), '--help'],
                source / 'TVMC',
            ),
            (
                'evaluation-help',
                [sys.executable, str(source / 'TVMC/evaluation.py'), '--help'],
                source / 'TVMC',
            ),
        ]
        for name, argv, cwd in commands:
            if cwd.is_dir():
                attempts.append(_run(argv, cwd, out, name, a.cpu_seconds, a.wall_seconds))
    missing_deps = [
        n for n in ('dotnet', 'draco_encoder', 'draco_decoder') if not inventory['executables'][n]
    ] + [n for n, present in inventory['python_modules'].items() if not present]
    result = dict(
        schema=1,
        status='dependency_blocked'
        if missing_deps or missing
        else 'entry_points_checked'
        if attempts
        else 'inventory_complete',
        scope='Local author-pipeline dependency preflight only; no full TVMC bitstream or comparative codec performance was produced',
        paper=PAPER,
        repository=REPOSITORY,
        reference_pin=PIN,
        source_root=str(source),
        source_identities=identities,
        missing_source_entries=missing,
        inventory=inventory,
        missing_dependencies=missing_deps,
        attempts=attempts,
        resources=dict(
            affinity=sorted(os.sched_getaffinity(0)),
            hard_address_space_bytes=2 << 30,
            per_entry_cpu_seconds=a.cpu_seconds,
            per_entry_wall_seconds=a.wall_seconds,
            child_peak_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
        ),
        compressed_bytes=None,
        compression_ratio=None,
        installs_or_downloads_performed=False,
        notes=[
            'Author code includes CPU tracking paths; GPU is not mandatory when CPU modes are selected.',
            'TVMC paper does not strictly require watertight input; open-surface behavior must be measured rather than assumed.',
            'TVMC remeshes and evaluates geometric surface distortion, so unchanged original vertex identities are not its output contract.',
            'The upstream license describes noncommercial academic/internal-research terms; source and binaries stay outside the project.',
        ],
    )
    (out / 'preflight.json').write_text(json.dumps(result, indent=2) + '\n')
    print(
        json.dumps(
            dict(
                status=result['status'],
                missing_dependencies=missing_deps,
                attempts=len(attempts),
                output=str(out / 'preflight.json'),
            )
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

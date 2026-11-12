"""Run the frozen experiment sequentially with a total wall/CPU budget.

Prepare data separately with datasets.py (no downloads); then this command runs
one child at a time. Each child also has a hard2GiBAS ceiling and<=8CPUs.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--wall-seconds', type=int, default=1800)
    p.add_argument('--cpu-seconds', type=int, default=1800)
    p.add_argument('--skip-million', action='store_true')
    args = p.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    options = {
        m: dict(quantization_ratio=1.0, max_span=64)
        for m in (
            'rdp-linear',
            'greedy-linear',
            'greedy-mixed',
            'split-cubic',
            'dp-linear',
            'dp-mixed',
            'dp-count',
        )
    }
    frozen = args.output_dir / 'frozen-options.json'
    frozen.write_text(json.dumps(options, indent=2) + '\n')
    scale = 'raw-zstd,delta,auto-predict,greedy-mixed,dp-mixed'
    jobs = [
        ('calibration', 'calibration', 1, None, 1),
        ('heldout', 'heldout', 8, None, 1),
        ('synthetic', 'synthetic', 1, None, 1),
    ]
    if not args.skip_million:
        jobs += [('million-1', 'million', 1, scale, 1), ('million-8', 'million', 8, scale, 1)]
    # Repeats are selected by calibration, not by heldout outcomes.
    jobs += [('heldout-repeat', 'heldout', 8, scale, 3)]
    started = time.monotonic()
    cpu0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    completed = []
    for name, split, threads, methods, repeats in jobs:
        used = resource.getrusage(resource.RUSAGE_CHILDREN)
        remaining_cpu = args.cpu_seconds - (
            used.ru_utime + used.ru_stime - cpu0.ru_utime - cpu0.ru_stime
        )
        remaining_wall = args.wall_seconds - (time.monotonic() - started)
        if min(remaining_cpu, remaining_wall) < 1:
            raise TimeoutError(
                'Overall experiment budget exhausted; completed child reports retained'
            )
        command = [
            sys.executable,
            '-m',
            'benchmarks.trajectory.run',
            '--data-dir',
            str(args.data_dir),
            '--output',
            str(args.output_dir / name),
            '--split',
            split,
            '--threads',
            str(threads),
            '--options-json',
            str(frozen),
            '--limit-address-space',
            '--memory-mib',
            '2048',
            '--work-mib',
            '256',
            '--cpu-seconds',
            str(int(remaining_cpu)),
            '--wall-seconds',
            str(int(remaining_wall)),
            '--repeats',
            str(repeats),
        ]
        if methods:
            command += ['--methods', methods]
        with (args.output_dir / (name + '.log')).open('w') as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=remaining_wall
            )
        if result.returncode:
            raise RuntimeError(f'{name} failed; inspect its retained JSON and log')
        completed.append(name)
        (args.output_dir / 'experiment-progress.json').write_text(
            json.dumps(
                dict(
                    completed=completed,
                    wall_seconds=time.monotonic() - started,
                    cpu_budget=args.cpu_seconds,
                    wall_budget=args.wall_seconds,
                ),
                indent=2,
            )
            + '\n'
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

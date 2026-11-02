#!/usr/bin/env python3
"""Rebuild the illustrated codec note with bounded CPU, RAM and wall time.

Requires the reports extra, latexmk and pdflatex. No compression or training is
run: diagrams are schematics, and the example table uses frozen study evidence.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import resource
import shutil
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def method_names(root):
    # Evaluate only the tuple concatenation of the advertised registry, never
    # import optional compressors or JIT code just to typeset documentation.
    env = {}
    for path in (root / "trajectory_codec/baselines.py", root / "trajectory_codec/api.py"):
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            name = target.id
            if path.name == "baselines.py" and name == "METHODS":
                env["BASELINES"] = ast.literal_eval(node.value)
            elif path.name == "api.py" and isinstance(node.value, ast.Tuple):
                env[name] = ast.literal_eval(node.value)
            elif path.name == "api.py" and name == "METHODS":
                # This expression is a fixed concatenation of tuple constants.
                def concat(n):
                    if isinstance(n, ast.Name): return env[n.id]
                    if isinstance(n, ast.Tuple): return ast.literal_eval(n)
                    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
                        return concat(n.left) + concat(n.right)
                    raise ValueError("Unexpected method-registry expression")
                return concat(node.value)
    raise ValueError("Method registry not found")


def build(root, output):
    started = time.monotonic()
    root, output = root.resolve(), output.resolve()
    source = root / "docs/codec-guide"
    if output == root or root.is_relative_to(output):
        raise ValueError("Output cannot be the project root or its ancestor")
    required = [source / "codec-guide.tex", source / "parts/method-catalogue.tex"]
    if not all(p.is_file() for p in required):
        raise ValueError("The guide's LaTeX sources are missing")
    names = method_names(root)
    catalogue = required[1].read_text()
    rows = re.findall(r"\\texttt\{([a-z0-9-]+)\}\s*&", catalogue)
    extras = {"dp-mixed-lp", "spatial-anchors-blend"}
    if len(rows) != len(set(rows)) or set(rows) != set(names) | extras:
        raise ValueError("Method catalogue no longer matches the implementation")
    report_path = root / "trajectory_agent/web/growfields/report.json"
    report = json.loads(report_path.read_text())
    if (report["metrics"]["raw_bytes"], report["metrics"]["browser_bytes"],
        report["visible_positions"], report["metrics"]["epsilon"]) != (3771741,177001,236045,.5):
        raise ValueError("Study has changed; review the fixed measurement table")
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    for filename in ("build_codec_figures.py", "build_agent_flow.py"):
        load_module(root / "scripts" / filename).build(figures)
    for p in required:
        dst = output / p.relative_to(source)
        if p != dst:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dst)
    with tempfile.TemporaryDirectory(prefix="trajectory-codec-guide-") as scratch:
        tmp = Path(scratch)
        shutil.copyfile(required[0], tmp / "codec-guide.tex")
        shutil.copytree(source / "parts", tmp / "parts")
        (tmp / "figures").mkdir()
        for p in figures.glob("*.pdf"):
            shutil.copyfile(p, tmp / "figures" / p.name)
        remaining = max(1, 150 - (time.monotonic() - started))
        run = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode",
                              "-halt-on-error", "codec-guide.tex"], cwd=tmp,
                             capture_output=True, text=True, timeout=remaining)
        log = (tmp / "codec-guide.log").read_text(errors="replace") if (tmp / "codec-guide.log").exists() else run.stdout + run.stderr
        if run.returncode:
            raise RuntimeError("LaTeX failed:\n" + log[-4000:])
        if any(s in log for s in ("Overfull ", "undefined references", "Citation `", "Reference `", "Missing character:")):
            raise ValueError("LaTeX layout/reference check failed; inspect the source")
        shutil.copyfile(tmp / "codec-guide.pdf", output / "codec-guide.pdf")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"],cwd=root,text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        commit = None
    paths = [*required, report_path, root / "docs/encoder-selection.md",
             root / "AGENTS.md", *sorted((root / "trajectory_codec").glob("*.py")),
             root / "trajectory_agent/selection.py", root / "trajectory_agent/cli.py",
             *(root / "scripts" / p for p in ("build_codec_figures.py", "build_agent_flow.py", "build_codec_guide.py"))]
    manifest = dict(schema=1, status="built", snapshot_commit=commit,
        advertised_methods=list(names), additional_dispatched_methods=sorted(extras),
        source_sha256={str(p.relative_to(root)):sha(p) for p in paths},
        output_sha256={str(p.relative_to(output)):sha(p) for p in [output/"codec-guide.pdf",*sorted(figures.glob("*.svg")),*sorted(figures.glob("*.pdf"))]},
        measurements="Frozen GrowFields full-bake comparison; no new benchmark run",
        diagrams="Deterministic schematic examples, not compression measurements",
        resources=dict(affinity=sorted(os.sched_getaffinity(0)),
                       hard_address_space_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
                       cpu_seconds=resource.getrlimit(resource.RLIMIT_CPU)[0],
                       wall_seconds=150, peak_self_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
        elapsed_seconds=time.monotonic()-started)
    (output / "build-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return output / "codec-guide.pdf"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/codec-guide")
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    limit = 2 << 30
    old_hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if old_hard != resource.RLIM_INFINITY: limit = min(limit, old_hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    cpu = 120
    old_hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    if old_hard != resource.RLIM_INFINITY: cpu = min(cpu, old_hard)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu,cpu))
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    try:
        print(build(args.source_root, args.output_dir))
    except (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired) as error:
        parser.exit(1, str(error) + "\n")


if __name__ == "__main__":
    main()

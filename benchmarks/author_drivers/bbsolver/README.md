# Reproduce the bounded bbsolver build

These are our fetch/build wrappers. They contain no third-party source,
executable, checkpoint or trajectory data. The author is Ilya Gusinski;
[bbsolver](https://github.com/ivg-design/bbsolver) is MIT licensed. The
[June 2026 preprint](https://arxiv.org/abs/2606.09741) describes key timing and
topology-consistent path reduction. Our benchmark uses its temporal solver,
not its animated-vector-path reduction.

The pinned author commit is `0a3478593cf16f08a3078c65281afa4acd0780dc`.
The fetched tarball SHA-256 is
`91ce8f786b0b7916c7f528c0976e0b0d9396d5704d4b4a03bfdef71cf973f2ff`.
The initial recorded discovery resolved `main` to this commit; the saved
reproduction fetcher requests the pinned commit directly.

Use this staged layout **outside Git**:

```text
EXPERIMENT/
  project/                    # this checkout or a copy of it
  authors/bbsolver/           # initially empty; copy the three wrappers here
```

Copy `fetch_author.py`, `build_bounded.py` and `build_replay_bounded.py` into
`EXPERIMENT/authors/bbsolver/`, then run them in that order with Python.
They resolve all generated files relative to their own staged location;
the replay build resolves the checkout at `EXPERIMENT/project/` and compiles
`benchmarks/bbsolver_replay.cpp` there. Do not run them directly inside this
repository's `author_drivers` directory.

The fetcher limits cumulative downloads to 64 MiB and extracted regular files
to 96 MiB. It preserves a request ledger and refuses existing download outputs.
All four dependency archives (Ceres 2.2.0, Eigen 3.4.0, oneTBB 2021.13.0 and
nlohmann-json 3.11.3) are already bundled in the pinned author source. The
unchanged author CMake is configured with forced local archives, so no
dependency-network fallback is needed. CMake, a C++17 compiler and system
BLAS/LAPACK must be available.

Builds hold `/tmp/trajectory-baseline-one-build.lock`, use one CPU and one
compiler job, and cap each process at 2 GiB address space. The author build
has a 600-second per-process CPU ceiling and 900-second whole-build wall
deadline; the small replay build has 90 CPU/120 wall seconds. Both enforce
the same 256 MiB combined external workspace limit. Failures remain in the
provenance JSON and log; the wrappers do not enlarge limits and retry.

The replay driver adds only bounded file I/O. It calls the unchanged author
`RequireKeyBundleJsonRoot`, `ParseKeyBundleJson` and `EvalKeysAt` functions.
It receives a complete author key bundle and the archived original clock,
and receives no original XYZ samples. `author_manifest.json` records both
executable hashes, linked decoder-library hashes, original source hashes
and our replay-driver source hash. Numerical author files are never patched.

The adapter uses the single predeclared `dp-hold-linear-bezier` profile,
non-spatial three-component properties, one job, and a conservative
`epsilon/sqrt(3)` scalar tolerance. Its maximum 8-track, 64-frame pilot keeps
all original clock samples and row IDs. Our complete packet Zstd-compresses
**all returned KeyBundle JSON fields**, exact float64 times, uint32 IDs and
framing. JSON size alone is not a compression result. Keys, ease scalars and
spatial tangent scalars are reported separately; this grammar differs from
our native polynomial-control grammar. Final float32 Euclidean replay
audits, complete packet bytes and CPU are authoritative. This diagnostic
does not claim complete-field storage or global post-entropy optimality.

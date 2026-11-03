# Rebuilding the MDZ and HRTC reference drivers

These are exact snapshots of the two I/O drivers used in the [cloth comparison](../../docs/demos/cloth/trajectory-baselines/README.md), plus MDZ's CMake file. The numerical author implementations remain separate, pinned dependencies. [pins.json](pins.json) records their archive URLs, checksums, settings and measured binary hashes. [NOTICE.txt](NOTICE.txt) preserves origins, changes and license notices; this directory does not grant a common permissive license to both drivers.

**Method identity.** MDZ's checked-in CLI measures compressed sizes in memory rather than saving a complete stream. Our transport retains each native compressed batch, selected method, cluster parameters and any exact first-frame predictor seed. Its clustering and adaptive schedule follow `MDZ_Compress<float, 2>` in the unchanged author header. HRTC's checked-in benchmark CLI disables decoded output and has only its padded `hudouble` reader active. Our driver connects binary double input/output to the unchanged `CompressorState<double>` / `DecompressorState<double>`. These are **author-core adaptations**, not unmodified CLIs or the papers' original archive formats.

## Sources and requirements

| Dependency | Pinned commit | License observed in that source |
| --- | --- | --- |
| HRTC | `2281eb34dca09f067ea77b1906cfac15d7b8955c` | GPL-3.0-or-later in source headers |
| HRTC integer encoding library | `6473bc232af1160538095daf598d6cb545323e5c` | Apache-2.0 declared in its README |
| SZ3 / MDZ | `db2eca3ea8ae526ee1328649a1caf1a691b45873` | Custom BSD-style terms, including a DOE acknowledgment |
| Bundled Zstd | 1.5.6, inside the pinned SZ3 tree | BSD terms in `tools/zstd/LICENSE` |

The measured platform was little-endian Linux x86_64, GCC/G++ 11.4, CMake 3.22.1 and Boost 1.74. Build requirements are GCC/G++ (C++11 for HRTC; C++17 for MDZ), GNU Make, CMake >=3.19, Boost headers/program_options library, Bash and the usual GNU `timeout`, `taskset` and `flock` tools. No system installation step, GSL, separate Zstd installation, or test-framework download is needed. SSE2 is enabled for HRTC's integer library. Other platforms are untested; native binary layouts are not an endian-neutral interchange format.

## Prepare an external workspace

From the project root, choose a workspace **outside the Git repository**:

```bash
export DRIVER_DIR="$PWD/benchmarks/reference_drivers"
export REF_WORK="/absolute/path/to/reference-builds"
mkdir -p "$REF_WORK/hrtc/source/integer_encoding_library" "$REF_WORK/mdz/source"
cp "$DRIVER_DIR/hrtc/hrtc_binary_io.cpp" "$REF_WORK/hrtc/"
cp "$DRIVER_DIR/mdz/transport.cpp" "$DRIVER_DIR/mdz/CMakeLists.txt" "$REF_WORK/mdz/"
```

Obtain the three source tarballs from the exact URLs in `pins.json`, saving them as `hrtc.tar.gz`, `integer-encoding.tar.gz` and `sz3.tar.gz` in `REF_WORK`. Limit combined source downloads to 64 MiB and verify the recorded SHA-256 values before extraction. The measured archives total about 4.9 MB. Each archive has one top-level directory:

```bash
tar -xzf "$REF_WORK/hrtc.tar.gz" -C "$REF_WORK/hrtc/source" --strip-components=1
tar -xzf "$REF_WORK/integer-encoding.tar.gz" -C "$REF_WORK/hrtc/source/integer_encoding_library" --strip-components=1
tar -xzf "$REF_WORK/sz3.tar.gz" -C "$REF_WORK/mdz/source" --strip-components=1
```

The resulting layout matches both source snapshots. Do not edit author numerical headers or substitute a newer source revision.

## Build, with bounded resources

The following commands serialize both builds on one allowed CPU, with a 2 GiB per-process address-space limit, 600-second per-process CPU ceiling and 900-second overall wall deadline. Keep the external workspace below 256 MiB. They reproduce the build recipe; they have not been re-executed as part of packaging these snapshots.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export REF_CPU="$(python -c 'import os; print(min(os.sched_getaffinity(0)))')"
timeout --kill-after=5s 900s taskset -c "$REF_CPU" bash <<'BUILD'
set -euo pipefail
ulimit -v 2097152
ulimit -t 600
exec 9>/tmp/trajectory-baseline-one-build.lock
flock 9

cd "$REF_WORK/hrtc"
make -C source/integer_encoding_library -j1 \
  'CFLAGS=-DNDEBUG -O3 -msse2 -fPIC -std=gnu++11' vcompress
mapfile -d '' objects < <(find source/integer_encoding_library/src \
  -type f -name '*.o' ! -name '*test*' -print0 | sort -z)
g++ -std=c++11 -O3 -msse2 -Isource/integer_encoding_library/include \
  hrtc_binary_io.cpp "${objects[@]}" -lboost_program_options -o hrtc_binary_io

cd "$REF_WORK/mdz"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target mdz_transport -j1
BUILD
```

Outputs are `REF_WORK/hrtc/hrtc_binary_io` and `REF_WORK/mdz/build/mdz_transport`. MDZ links the pinned bundled Zstd statically; HRTC uses system Boost program_options. A different toolchain or build path can produce a different executable hash. The hashes in `pins.json` identify the **measured binaries**, not a promise of bit-identical rebuilding.

## Packets and fresh decoding

Use [mdz_reference.py](../mdz_reference.py) and [hrtc_reference.py](../hrtc_reference.py) for complete mesh packets. Their `encode_candidate` and `decode_archive` calls accept the external executable as `binary=...`; no numerical core is registered as a native project codec. A packet includes the actual stream(s), all required reconstruction settings/seeds, exact float64 timestamps, exact triangle connectivity and decoder identity. Neither decoder reads the original coordinates, training data, or an encoder's retained state. Fresh decoding uses a clean temporary directory and requires only the packet, project Python code, the exact matching decoder binary and its runtime libraries.

The adapters deliberately reject a decoder whose SHA-256 differs from the archived identity. A rebuilt binary can create and decode **new** packets with its new identity. To replay a historical packet, retain the matching historical binary; do not rewrite its identity field. Published evidence contains hashes and measurements, while the large archive files and binaries remain outside Git.

MDZ transports three frame-by-vertex float32 planes; HRTC transports frame-major `(T, 3N)` float64 values lifted exactly from source float32 XYZ. Both allocate a conservative scalar tolerance `nextafter(epsilon / sqrt(3), 0)`, then audit reconstructed float32 Euclidean error at every original sample. Timestamps are preserved in the wrapper; the author predictors operate over frame order. All 240 source frames are retained in this study.

Profiles are frozen in `pins.json`: MDZ adaptive batches of 10 or the full sequence; HRTC quantization ratios 0.1/0.25/0.5/0.75 with block size 1024 and integer encoder 14. Calibration selected MDZ `adp-full` and HRTC `qp25` before evaluation. Build limits above are separate from the benchmark's one-CPU, 90-second-per-trial and concurrent 2 GiB address-space limits.

Run `sha256sum -c SHA256SUMS` from this directory to verify these reproduction materials. The source snapshots are byte-for-byte copies of the measured drivers; their original comments about an external location describe the experiment's build workspace.

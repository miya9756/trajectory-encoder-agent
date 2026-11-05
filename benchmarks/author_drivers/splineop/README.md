# SplineOP transport for the knot-allocation pilot

`transport.cpp` is first-party I/O, selected-path extraction and independent
reconstruction checking. All optimization, candidate-state generation, speed
estimation and interval-cost routines come from the unchanged MIT author files
in [SplineOP](https://github.com/nicolascecchi/SplineOP). They are fetched and
built outside the product tree. The benchmark does not download or compile
anything at runtime.

The ranked reference uses author commit
`45f91dec5b2b98e16b2c2974a45fac7365d7a0e6` (2025-12-01). This is the genuine
penalized implementation, including its propagated-velocity approximation;
it is not a new implementation of the exact functional dynamic program in
[the SPOP paper](https://eurasip.org/Proceedings/Eusipco/Eusipco2025/pdfs/0002687.pdf).
The current author release `197b5fbe98277722761244173d9ba0b1c0d51f8a` is retained
as a correctness diagnostic: its prefix-sum indexing fails the independent
interval-cost checks. No numerical-core patch is used in the ranked baseline.
The historical revision passes all 144 synthetic interval checks. This pin
selects audited source, not a variant selected by its evaluation-set rate.

Build against Eigen 3.4.0 and these eight unchanged source/header files:
`SplineOP`, `QuadraticCost`, `Faulhaber`, `SpeedEstimator` (`.cpp` and `.h`).
Keep the author's `LICENSE.md` beside the fetched sources. The study protocol
records every source, driver and binary SHA256 and the exact build command.
The original [historical MIT notice](LICENSE-SplineOP-45f91dec.md) and
[current MIT notice](LICENSE-SplineOP-197b5fbe.md) are also retained here.
For example, with literal paths substituted:

```sh
g++ -std=c++17 -O2 -DNDEBUG -DEIGEN_DONT_PARALLELIZE \
  -I/usr/include/eigen3 -I/AUTHOR/src transport.cpp \
  /AUTHOR/src/SplineOP.cpp /AUTHOR/src/QuadraticCost.cpp \
  /AUTHOR/src/Faulhaber.cpp /AUTHOR/src/SpeedEstimator.cpp -o /BUILD/splineop
```

Build and run under the shared benchmark lock, with one CPU, one numerical
thread, at most 768 MiB address space and 90 CPU/wall seconds. No global
installation, pybind frontend or downloaded Eigen dependency is needed.

`--probe` emits direct `[s,t)` SSE checks for all 36 nonempty intervals of four
nine-frame XYZ signals. `fit INPUT OUTPUT NSTATES VARIANCE SEED BETA WINDOWS...`
consumes `SPOPIN01`, two little-endian uint32 values `(frames,3)`, and frame-major
float64 XYZ. It emits selected knots/heights, one initial velocity and a
certificate comparing the penalized objective with direct reconstruction.
It also checks propagated velocities and the selected initial-speed candidate.
The initial speed is recovered from the first retained endpoint's speed;
the author's global last-written initial-speed index is not used.

The author objective sums half-open segments and therefore excludes the final
sample's residual. This convention is separate from the latest release's
prefix-sum regression. The adapter always audits **all** original float32 XYZ
samples, including that endpoint. It keeps SSE-ineligible hard-bound fits only
as clearly labeled diagnostic rate–distortion operating points.

The common Zstd3 packet stores exact float64 clocks, original uint32 track IDs,
integer segment endpoints, float64 knot heights and one float64 initial
velocity per track. No source data or author executable is needed to decode.
For `S` segments in three dimensions this is `3(S+2)` real scalars plus knot
indices; comparing segment counts alone would hide the difference from C0
linear or cubic control-vector models. Analytic C1 continuity is in the
sample-index parameter; the actual quality contract concerns the final
float32 samples at their stored original timestamps.

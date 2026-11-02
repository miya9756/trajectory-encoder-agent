# Dense trajectory codec benchmark protocol

The benchmark measures a **lossy position codec at original sample times**. It
does not measure tracker accuracy, continuous physical motion, derivative error,
or spline shape similarity. A pause and a moving interval at the same positions
are distinct because their timestamps are retained.

## Real data and fixed selection

Inputs are the user's already-local public dataset copies. Preparation never
downloads data or loads image or predicted-depth arrays. Real prepared files stay
in the local experiment data directory; they must not be committed or redistributed.

The local direct-file inventories are 11,000 Kubric MOVi-F clips from DOT, eight
TAPVid-3D ADT clips, 156 PStudio clips, and 2,457 DriveTrack clips. Nested `tmp/`
directories are excluded because they include duplicate or alternate local files.
ADT therefore covers one locally available scene and cannot establish generality
over the complete ADT dataset. All selected clips retain **all original tracks and
all frames**. No track or clip is chosen by motion, visibility, fitting success,
or compressibility.

Before algorithm tuning, sort each direct inventory by
`SHA256(UTF8(dataset + "/" + filename))`. The first three Kubric clips and first
one from each 3D source form calibration. The next six Kubric clips and next two
from each 3D source form heldout quality cases. The following 512 Kubric clips
form a separate, disjoint million-track throughput experiment. This gives exactly
1,048,576 distinct source tracks in 512 real clips, never repeated copies of an
easy example. The frozen selection, source file hashes, inventory name digests,
shapes, dtype conversion, and visibility counts appear in `manifest.json`.

The split was frozen in `selection-frozen.json` with SHA256
`2f51c47500d75601a0d8f408e486f51661a0371f836b5428c806cc894738c40c`.
This is a reproducible experiment partition, not a claim that it matches the
tracking datasets' training/test partitions or that these clips are independent
scenes. Calibration controls method settings; heldout labels must not control them.

## Coordinate and visibility contract

DOT's Kubric preprocessing [explicitly concatenates 2D target points with
`1 - occluded`](https://github.com/16lemoing/dot/blob/main/preprocess.py).
Its [dataset reader](https://github.com/16lemoing/dot/blob/main/dot/data/movi_f_dataset.py)
normalizes the first two channels by image width/height minus one. Consequently
the local `(2048, 24, 3)` files contain **x pixels, y pixels, visibility**, not XYZ.
The third channel is checked to contain only zero and one. Native pixel positions
are used without rescaling; coordinates outside the image are retained.

The official [TAPVid-3D format](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid3d/README.md)
defines XYZ positions in meters and a separate visibility mask. The local numeric
keys are `tracks_XYZ` and `visibility`; source arrays `(T,M,3)` are transposed to
the codec's `(M,T,3)` layout. The released camera-coordinate trajectories are
used as supplied, without camera-motion removal. Only those numeric keys are
loaded, with NumPy pickle loading disabled.

The benchmark encodes **source-visible positions**, preserving the source
visibility mask exactly. Invisible coordinates are not reconstructed or audited;
the decoder emits NaN there. This is an explicitly masked-data compression task:
it must not be described as preserving the complete occluded physical trajectory.
The raw baseline stores the same visible coordinates and the same mask, so invisibility
cannot create a favorable ratio by changing the baseline's task. Visible nonfinite
coordinates fail preparation instead of being silently dropped. Tracks that never
become visible remain present, including their all-false masks. Temporal fitters
must start a new run after every invisible interval.

Coordinates are explicitly converted to float32 for a consistent codec reference.
The manifest records original dtype and maximum source-to-reference Euclidean
rounding error over visible samples. Codec distortion is measured against the
float32 reference; this conversion is not counted as an algorithmic achievement.
Sample times are exactly the float64 frame indices `0,...,T-1`, because these local
annotation files do not supply capture timestamps. No physical frame rate is assumed.

## Error, byte accounting, and runtime

Use synchronized Euclidean position error after the complete binary file has been
decoded and cast back to the reference dtype. Every visible position in every
track must satisfy its tolerance. Report failure rather than discarding a method,
track, clip, or outlier. The fixed tolerances are **0.1, 0.5, 1.0 pixels** for
Kubric and **0.001, 0.01, 0.05 meters** for TAPVid-3D. These are units-based test
budgets rather than per-method or per-clip choices. Maximum error, RMS error, and
retained valid-sample count accompany each result.

Report the length of the actual self-contained binary object, including its
header, timestamps, packed visibility, payload descriptors, codebook/model data,
fallbacks, and entropy-stream overhead. Ratios use the same raw packed object as
denominator. A raw-Zstd comparator uses the same fields and Zstd level as other
methods. For segment DP, any optimum claim applies only to the stated finite
candidate family and additive **pre-entropy** byte objective; subsequent Zstd
compression can reverse that ordering. All per-input model selection and final
checks belong in encoding time. Record JIT compilation separately from steady
runtime; do not silently include it for one method and omit it for another.

Quality tables distinguish per-source results, aggregate actual byte totals,
and an equally weighted per-source summary. Do not average millions of 2D samples
and a handful of 3D clips into an unexplained single winner. Report every implemented
method under the same tolerance, hardware, thread count, container, and validation
contract. A representative repeated timing can use three repetitions and a median;
label single complete measurements and cold compilation time honestly.

The million-track experiment actually encodes, decodes, and audits all 512 clips.
Report source loading separately from codec runtime, stream bounded clips/chunks,
and include actual bytes and audited sample counts. Hash verification can be a
separate reproducibility pass. A million-track result cannot be an extrapolation
from one clip. Compare one CPU thread against a fixed multi-thread count using
the same data and settings; this machine has no verified available GPU, so no GPU
throughput is claimed.

## Synthetic diagnostic cases

`synthetic_cases()` uses seed 20261101, 64 tracks, 96 irregular sample times,
three dimensions, and float32 references. It separately tests stationary, linear,
quadratic, cubic, smooth oscillation, stops, corners, noisy smooth motion, random
walks, coherent field motion with independent residual noise, and visibility gaps
including an entirely invisible track and an isolated visible sample. These controlled
examples expose failure modes and spatial reuse opportunities, but must not be
combined with the real-data headline or substituted for the real million-track run.

Reproduce preparation with:

```bash
python benchmarks/trajectory/datasets.py --data-dir /path/to/local/experiment/data
```

Individual root paths can be changed with `--kubric-root`, `--adt-root`,
`--pstudio-root`, and `--drivetrack-root`. The frozen inventory check intentionally
fails if the directory contents change in a way that changes the selection.

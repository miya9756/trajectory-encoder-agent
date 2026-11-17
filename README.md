# Trajectory Encoder Agent

**A bounded compressor for dense trajectories and meshes.** Give it positions `X[tracks, frames, xyz]` and a maximum error `epsilon`. It tries a fixed list of candidate encoders, freshly decodes each result, checks every original observation against `epsilon`, and keeps the smallest complete archive that passes. Decoding needs only the archive.

The default candidates are deterministic CPU code in this repository and need no installed program, no hosted model and no API key. Published encoders (MDZ, HRTC, SPERR, PFPL, Mix-Piece) and a PLAS + HEVC video route stay available as optional candidates with their own pinned binaries.

**[The paper (PDF)](paper/trajectory-encoder-agent.pdf)** is the one document for readers: method, formats, every measurement and how each part was found and tested, main text and supplement in one file. · [Architecture map](ARCHITECTURE.md) · [Evidence index](docs/evidence.md)

## Quick start

Python 3.10 or newer. The hard process limits need Linux. From this checkout:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

This installs one command, `trajectory`. `python -m trajectory_agent` is the same program.

Make a small example field, compress it, and decode it again:

```bash
python scripts/make_example.py --output-dir example-data

trajectory compress example-data/tracks.npy \
  --times example-data/times.npy --valid example-data/valid.npy \
  --epsilon 0.005 --profile balanced \
  -o example.trc --output-dir runs/compress

trajectory decode example.trc -o restored.npy
```

`example.trc` is the accepted archive. `runs/compress` holds the evidence for the choice:

| File | Contents |
| --- | --- |
| `decision.json` | the selected method and its options |
| `evidence.json` | every candidate tried, including failures |
| `summary.json` | final complete bytes, identities, coverage and audit result |
| `report.html` | the same, readable |

Inputs are C-order `.npy` arrays. `--times` and `--valid` are optional; births, retirement and visibility gaps are supported. `epsilon` bounds the Euclidean error of every observed position at its original time. Output paths must be new: a run never overwrites earlier evidence.

<a id="usage"></a>
## Usage

| Command | What it does |
| --- | --- |
| `trajectory capabilities` | list the methods and profiles for a scope, without loading any codec |
| `trajectory inspect PATH` | describe a source field or a mesh-sequence file |
| `trajectory select INPUT` | run the selection on a pilot only (point fields) |
| `trajectory compress INPUT` | select, encode and audit the complete field |
| `trajectory decode ARCHIVE` | decode any archive this project wrote |
| `trajectory compact ARCHIVE` | lossless outer compaction of an archive |
| `trajectory frame FILE` | read one frame of a mesh sequence |
| `trajectory player` | local viewer (serve, export) |

`compress` works on four kinds of input, called scopes. `--scope` sets one explicitly; otherwise the inputs decide.

| Scope | Input | Chosen when | Default candidates |
| --- | --- | --- | --- |
| `trajectory` | a streamed point field | no other flag applies | `balanced`: native encoders, chosen on a pilot |
| `observed-field` | points with identities, labels, births or retirement | `--track-ids`, `--organ-labels`, `--decoder`, `--candidate`, `--objective` or `--plas-python` is given | `sparse`: four rows, no installed program |
| `mesh` | a fully visible fixed-topology mesh | `--triangles` is given | `sparse`: four staged pipelines, no installed program |
| `mesh-sequence` | a long mesh sequence in indexed temporal blocks | `--block-frames` or `--codec` is given | one named codec per run |

To see what can run on your data before loading anything numerical:

```bash
trajectory capabilities --scope observed-field
trajectory capabilities --describe mesh-staged/portfolio
```

Each workflow keeps its own options; `trajectory compress --scope mesh --help` shows them. Every run takes explicit limits (`--memory-mib`, `--work-mib`, `--cpu-seconds`, `--wall-seconds`), and a limit is never raised to rescue a candidate.

<a id="point-fields"></a>
### Point fields

The quick start above is this workflow. It streams: a selection runs on a pilot of tracks, the field is then encoded in batches with the chosen method, and every batch is decoded and audited as it is written. The profiles `quick`, `balanced` and `thorough` are three finite lists of native encoders, not levels of optimality. `trajectory select` runs the pilot alone.

<a id="observed-fields"></a>
### Observed fields

Points that keep an identity, with births, retirement or gaps. Every candidate is measured on the complete field, so the winner is exact for the list.

```bash
trajectory compress tracks.npy --times times.npy --valid visible.npy \
  --track-ids ids.npy --epsilon 0.5 --output-dir observed.run

trajectory decode observed.run/archive.trc --output-dir decoded-observed
```

The default profile, `sparse`, has four rows: differences in time, polynomial pieces, and an integer linear base with sparse corrections in two row orders. The rank of the base is not a list of rows: it is [computed from the spectrum](#the-rank-of-the-base) of each group of tracks. `with-sparse` puts the author encoders beside them and needs their binaries (`--decoder mdz=/abs/path/mdz_transport --decoder hrtc=/abs/path/hrtc_binary_io`, repeated when decoding); `with-video` and `with-video-cuda` add the PLAS + HEVC route. `--profile fast` runs the one row `basis+sparse` and nothing else ([what that costs](#the-fast-profile)).

A field above the selector's limits (about a million point-frames) is cut into tiles of spatial neighbours, each a complete selection:

```python
from trajectory_agent.tiled_field import select_tiled_field, decode_tiled_field

blob, plan = select_tiled_field(X, times, valid, epsilon)   # the default profile
field = decode_tiled_field(blob)
```

<a id="meshes"></a>
### Meshes

Float32 positions `(vertices, frames, 3)`, integer triangles `(faces, 3)` and an optional clock. Every vertex exists at every frame and the topology is fixed.

```bash
python scripts/make_mesh_example.py --output-dir mesh-example

trajectory compress mesh-example/X.npy \
  --triangles mesh-example/triangles.npy --times mesh-example/times.npy \
  --epsilon 0.002 -o mesh-example.trc --output-dir mesh-example.run
```

The default measures the four `sparse` pipelines: a linear base at the rank its spectrum asks for, a fitted rig of 64 bones, and rigs of 32 and 64 bones under a linear base of rank 64, each closed by sparse corrections. `--pipelines with-sparse --decoder mdz=/abs/path/mdz_transport` adds the six MDZ pipelines. `--pipelines fast` measures only the linear base with sparse corrections, in about a fifth of the time ([what that costs](#the-fast-profile)). `--profile balanced` measures the older native mesh codecs instead and accepts float64.

From Python, and for a mesh above 8,192 vertices (its vertices are tiled, its triangle list is stored once):

```python
from trajectory_agent.staged_mesh import select_staged_mesh
from trajectory_agent.tiled_mesh import select_tiled_mesh, decode_tiled_mesh

blob, plan = select_staged_mesh(X, times, triangles, epsilon)
blob, plan = select_tiled_mesh(X, times, triangles, epsilon)
```

<a id="long-mesh-sequences"></a>
### Long mesh sequences

A long sequence is cut into blocks of frames, each a small mesh problem, with an index for seeking:

```bash
trajectory compress X.npy --triangles triangles.npy --times times.npy \
  --epsilon 0.005 --codec temporal --block-frames 64 -o sequence.mseq

trajectory inspect sequence.mseq
trajectory frame sequence.mseq --index 120 -o frame.npy
trajectory decode sequence.mseq -o restored-sequence.npy
```

`--codec` is `temporal`, `delta`, `mesh-graph` or `mesh-balanced`, or an author codec (`mdz`, `mdz-joint`, `mdz-selector`, `pfpl`) with `--binary`. `frame --time 12.35` interpolates between decoded frames; the error bound holds at the original sample times only.

### Decoding and playback

`trajectory decode` reads the format name from the file and looks it up in a fixed registry. An archive written by an author encoder needs that encoder's binary named again (`--decoder NAME=PATH`); archives of the default profiles need nothing. With `--output-dir` it writes `X.npy`, `times.npy` and `metadata.json`, plus visibility, identities, labels or triangles when the archive holds them.

```python
from trajectory_agent.archive import decode_archive

record = decode_archive(open('example.trc', 'rb').read())
```

`trajectory player serve --archive-dir DIR` starts a local viewer, and `trajectory player export field.trc -o preview.tview` writes a bounded preview for it.

## How it works

Every scope goes through the same five parts:

| Part | Where | Role |
| --- | --- | --- |
| One record | [`trajectory_codec/field.py`](trajectory_codec/field.py) | `Field` holds positions, times, visibility and, when present, triangles, identities and labels |
| One catalogue | [`trajectory_common/catalogue.py`](trajectory_common/catalogue.py) | the candidates and profiles of every scope, as plain data |
| One adapter | [`trajectory_agent/candidates.py`](trajectory_agent/candidates.py) | runs any catalogue row on a field, calling the matching codec |
| One search loop | [`trajectory_agent/candidate_search.py`](trajectory_agent/candidate_search.py) | measures the candidates in order and keeps the smallest passing result |
| One decoder registry | [`trajectory_common/archive_registry.py`](trajectory_common/archive_registry.py) | maps an archive's format name to one product decoder |

A candidate is usually a path through a few stages, and the catalogue holds a row for every defined combination:

| Stage | Values |
| --- | --- |
| order of the points | as given, or along a Morton curve |
| stack of bases | none; a lattice; an integer linear base, at rank 16, 32 or 64 or at a rank computed from its spectrum; a fitted integer rig of 16 to 128 bones; a rig under the linear base |
| coder for what the bases leave | MDZ (every sample, quantized), or sparse corrections (only the samples a base leaves outside `epsilon`) |
| side information | triangles, identities and tile placement in compact exact packets |

A base promises nothing; the last stage bounds the error, and the audit checks the sum. The search space grows by adding a value to a stage, which then meets every value of the others.

<a id="the-rank-of-the-base"></a>
**The rank of the base.** A linear base under sparse corrections trades a model for exceptions: every further curve costs coefficients and saves corrections. The decomposition that fits the base gives its truncation at every rank, so before anything is encoded the row estimates the total for ranks 1 to 512 in half-octave steps (the entropy of the quantized coefficients and curves, of which samples fall outside `epsilon`, and of their corrections) and takes the smallest. The estimate has no fitted constant. On the twelve mesh fields of the study it named the best of the ranks we had measured in 31 of 36 cases, and its worst miss cost 4.4%. The ranks it asks for run from 1 at a loose tolerance to 384 on a garment and 256 on a tile of fluid at a tight one. [`trajectory_codec/native/spectrum_rank.py`](trajectory_codec/native/spectrum_rank.py) is the whole of it; the rank is stored in the model, so the decoder does not repeat the estimate. [ARCHITECTURE.md](ARCHITECTURE.md) maps every module and says where to make a change.

<a id="what-is-guaranteed"></a>
## What is guaranteed

- Every candidate is decoded from its serialized bytes and every original observed position is checked against `epsilon` before it can win.
- A failed, partial or timed-out candidate is recorded as evidence and never wins.
- Sizes count the complete archive: models, indices, identities, permutations and all decoder side information.
- Identities, clocks, dtype, visibility and mesh topology are returned unchanged. Dropping observations requires explicit permission and is accounted separately.
- Each run has explicit limits on CPU, threads, memory, workspace and wall time. A limit is never raised to rescue a candidate.
- Archive bytes never choose a module or an executable. Decoders come from the fixed registry and from binaries the caller names.

Decoding without the source validates the archive's structure and identity. Only the encoder-side audit against the original data certifies the error bound. The bound covers positions at the original sample times; it says nothing about normals, velocities or motion between samples.

## Results

All numbers are complete archives that passed the audit on every observation. Rates are bits per observed position; raw float32 positions cost 96. The tolerance is `0.0005 ×` the diagonal of the first frame's bounding box, 0.05% of the object size (0.5 source units for GrowFields).

**The study: thirteen fields the system was developed on.**

| Dataset | Default selector, MB | bits | Earlier selector, MB | Best published encoder alone, MB | Encode, s | Decode, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GrowFields (1 point field with births) | **0.038** | **1.29** | 0.080 | 0.141 (HRTC) | 3.8 | 0.08 |
| Cloth (6 meshes) | **2.239** | **3.40** | 3.285 | 4.403 (MDZ) | 253 | 2.23 |
| DeformingThings4D (6 meshes) | **0.591** | **1.87** | 0.918 | 2.539 (MDZ) | 111 | 1.00 |

`Default selector` is what `trajectory compress` runs when no profile is named. `Earlier selector` is the list before the sparse coder: the same bases followed by MDZ, plus HRTC for points. Encode time covers every candidate, a fresh decode and the audit, summed over the fields of a dataset on one CPU core.

![Rate against measured RMS error on the three datasets of the study.](paper/generated/rd_rms.png)

**Data the additions were not developed on.**

| Source | First selectors | Bases under MDZ | Sparse, ranks 16/32/64 | Default now |
| --- | ---: | ---: | ---: | ---: |
| 16 new animated characters (DeformingThings4D) | 8.49 | 3.43 | 2.27 | 2.23 |
| 5 captured Gaussian scenes (Dynamic 3D Gaussians, 393,883 foreground centres) | 4.69 | 3.64 | 2.31 | 2.29 |
| 5 classic mesh animations (Sumner and Popović), cut into vertex ranges | 8.81 | 5.40 | 3.60 | 3.57 |
| the same five meshes sent whole through the tiled selector | – | – | 2.81 | 2.77 |
| 4 fluid trajectories (Water-3D) | 7.27 | 7.27 | 7.26 | 5.17 |

The first two columns were run once on data that was new at the time, under plans written beforehand. The last two were run under the same rule, but after those sources had been used to test the earlier lists, so they are weaker evidence; the paper says which fields the sparse coder and the rank estimate were designed on. At this tolerance the computed rank matters most for the fluids; at the tightest one (`0.0001 ×` diagonal) it takes the new characters from 4.39 bits to 3.64 and the fluids from 13.4 to 10.9.

<a id="the-fast-profile"></a>
**The `fast` profile: one path, no choice.** `fast` holds the single row `basis+sparse` in both the observed-field and the staged-mesh scope: the linear base at its computed rank, with sparse corrections. It wins 148 of the 169 selections of the study on its own. Size is relative to the default selection of the same input, as a total over the fields of a source.

| Source | Size at strict tolerances | Worst single field or tile | Encode time, middle tolerance |
| --- | ---: | ---: | ---: |
| Cloth (6 meshes, the study) | 1.000 | 1.00 | 57 s against 253 s |
| DeformingThings4D (6 meshes, the study) | 1.03 to 1.05 | 1.18 | 20 s against 111 s |
| 19 further characters | 1.02 to 1.08 | 1.30 | not timed alone |
| 16 ranges of the classic meshes | 1.00 to 1.01 | 1.07 | not timed alone |
| GrowFields (1 field) | 1.00 to 1.01 | 1.01 | not timed alone |
| 5 Gaussian scenes, tiled | 1.01 to 1.02 | 1.07 | not timed alone |
| 4 fluid trajectories, tiled | 1.000 | 1.01 | not timed alone |

The two study rows were measured as their own series; the others are read from the sizes the default selection recorded for this row on every input, so no new data was touched. Use `fast` when encoding time matters and a few percent do not; it is the wrong choice for a character whose motion a rig describes much better than a linear base (the 1.30). What the full list adds over it is the rig for skinned characters and the Morton order for point fields.

## Conclusions

- **One path wins most selections, once its rank is computed.** With published encoders and compositions of them on the list, eight different candidates won across the 169 selections of the study, none in a majority, and the choice was worth a factor of up to 2.9 between datasets. With sparse corrections and the linear base at three fixed ranks, seven won. With the rank computed from the spectrum, the linear base with sparse corrections wins 148 of 169: every garment at every tolerance. What the loop still decides is a rig for skinned characters (18 selections) and the order of a point field (3).
- **A choice on the list can turn out to be a parameter.** The three rows at rank 16, 32 and 64 were three samples of a quantity that runs from 1 to 384 on this data. Computing it made the list shorter and faster and the archives smaller: cloth went from 4.11 bits to 3.40, and fluid particles, which we had recorded as out of reach of any base, from 7.26 to 5.17.
- **What is on the list matters more than refining one member.** Optimal breakpoints, shared breakpoints, lossy video, a per-tile choice of motion model and two learned components each moved a result by a few percent or made it worse. Three added stage values (the linear base, the fitted rig, sparse corrections) each cut archives by a sixth to a half where they fit.
- **A hard bound rewards storing nothing.** Under a bound on the worst point, a sample the base already places within `epsilon` needs no bits. On animated characters at the middle tolerance that is 99% of the samples, and on cloth 87%.
- **The default no longer needs anyone else's binary.** The self-contained lists produce 47%, 68% and 64% of the earlier selector's bytes on the three datasets, are smaller than it in every one of the 169 cases, and decode on any machine to the same bits.
- **Where it does not help is recorded.** At the tightest tolerance (`0.0001 ×` diagonal) on Gaussian scenes most samples need a correction, and the earlier `with-sparse` list, which kept the MDZ rows beside sparse rows of fixed rank, was 1.8% smaller than the default is now. The rank estimate is an estimate: 5 of the 169 study selections and 14 of 280 selections on further meshes are larger than with three fixed ranks, by 0.6% and 2.0% at most. Fluids remain the most expensive data here at every strict tolerance. Lossy video fails the bound on the worst point by an order of magnitude.
- **Selection costs time.** The default selectors took 1.8 times as long as the earlier ones on the study (about 42 s for a garment of 3,600 vertices and 240 frames, on one core), and a high rank costs decoding time (0.37 s for that garment where rank 64 took 0.26). This is an encode-once tool. Since those runs the base's product and the rank estimate were made faster without changing a byte of any archive: on 48 check encodes of the study's fields, encoding takes 24% less time and decoding 54% less (that garment through `basis+sparse` alone: 7.6 to 5.5 s and 0.38 to 0.14 s). The tables keep the study's timings, which have not been measured again.

## What is next

1. **The rest of a dynamic Gaussian scene.** Positions with births and retirement are one attribute. Scales, rotations, opacity and appearance, the background Gaussians, and evaluation by rendered image quality come next; this is the route by which the tool becomes a module of a dynamic Gaussian system.
2. **The other choices that may be parameters.** The rank of the base above a rig is still fixed at 64, the bone count is still two rows, and whether a rig lies under the base is still decided by encoding both. Each is a candidate for the treatment the rank got: an estimate from the fit, checked against measured archives before it replaces rows.
3. **Contract questions that are worth bytes.** If the consumer does not need the triangle list in its original order, 16 to 22 bits per triangle become about 2 to 4. If the rows of a Gaussian field may be reordered, the stored row placement (7 to 8% of a tile) disappears. Both are decisions for the caller, not the codec.
4. **Selection time.** The sparse rows are Python and NumPy; the rig fits and the search over coefficient steps dominate, and a tile is allowed 120 s of which the slowest measured tile used 52. The profile `fast` answers this for a caller who accepts one path. For the full list, what remains is a compiled inner loop and one decomposition shared between the rows that differ only in order.
5. **Models shared across tiles.** A large field stores one base per tile. A rig or a basis shared by the whole field is the obvious next stage value.
6. **Fluids.** A base of rank 128 to 256 on a tile of 600 particles is a transform, not a model of the motion. A candidate built on neighbourhood prediction is still the missing row.
7. **Stronger evidence.** A test of the sparse coder and of the rank estimate on data that is new when it runs, held-out cloth, and a comparison with published animated-mesh rates in the error measure of that literature.
8. **A supplied rig.** When the data comes with a skeleton, use it instead of fitting one.

<a id="reproducing-the-study"></a>
## Reproducing the study

The study is one driver. A case is one field, one series and one setting, run as a verified encode in its own bounded process and a cold decode in a second one.

```bash
python -m benchmarks.rd_study preflight --fields fields.json --output study.run
python -m benchmarks.rd_study run --fields fields.json --output study.run --series selector
```

`fields.json` lists the input arrays with their hashes; `--series` is a comma-separated subset (`selector`, `sparse-spectrum`, `sparse-basis`, `sparse-rig`, `mdz`, `hrtc`, ...), and series that wrap an author encoder take `--binary NAME=PATH`. The driver snapshots and hashes the source tree before the first case and stops if it changes. A rerun must reproduce sizes and errors exactly.

The paper's figures and tables are generated from hash-pinned point files, with no number typed by hand:

```bash
python -m pip install -e '.[reports]'
make -C paper
```

That runs `paper/make_assets.py`, builds the main text and the supplement, and joins them into `paper/trajectory-encoder-agent.pdf`. The recorded runs behind every earlier result are under `docs/`, indexed by [docs/evidence.md](docs/evidence.md).

Tests, each module in its own bounded process:

```bash
python scripts/run_tests.py --memory-mib 2048 --cpu-seconds 240
```

## More

- [AGENTS.md](AGENTS.md): rules for changing the code, and the test commands.
- [Selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md): for an external coding agent driving a selection.
- [Source provenance](SOURCE_PROVENANCE.json): extraction history and attribution. The published encoders keep their references; see the paper's bibliography.

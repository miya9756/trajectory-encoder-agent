# Trajectory Encoder Agent: reference for agents

This is the complete reference for driving the tool: every command, scope, profile and option that changes a guarantee, what a run writes, and what the recorded results say about each choice. It is written for an AI agent (or a person) running compressions. People new to the project start with [README.md](README.md). To change the code, read [AGENTS.md](AGENTS.md) and [ARCHITECTURE.md](ARCHITECTURE.md) first.

<a id="procedure"></a>
## Procedure

1. **Name the input.** Find its scope in the [scope table](#usage): a streamed point field, an observed field (identities, births, retirement or gaps), a mesh, a long mesh sequence, a 4EVER scene, or a dynamic 3D Gaussian scene.
2. **Discover before importing.** `trajectory capabilities --scope SCOPE` and `trajectory capabilities --describe SCOPE/PROFILE` list the candidates and profiles without loading any codec. Use them, not the code, to learn what can run.
3. **Settle the contract with the caller.** `--epsilon` is the largest Euclidean error of any observed position, in the units of the data. Losing tracks or samples, reordering primitives (`--allow-reorder`) and author encoders (`--decoder NAME=PATH`) are the caller's decisions. Never assume them.
4. **State the limits.** Pass `--memory-mib`, `--work-mib`, `--cpu-seconds` and `--wall-seconds`. A candidate that hits a limit fails; it is never rescued by a larger budget.
5. **Run into a new directory.** `trajectory compress ... -o OUT --output-dir RUN`. Outputs must not exist; a run never overwrites evidence. From Python, [`compress`](#python) returns the accepted file with its audit instead.
6. **Read the outcome from the files, not from the exit message.** `summary.json` with `status: pass` names the accepted archive. A run that ended in `failure.json`, a timeout or an empty selection has no result; report it as it is.
7. **Report the complete size.** Archive bytes include every model, index, permutation and side table. Quote `summary.json`, not a candidate's partial size.

Do not:

- present a pilot (`trajectory select`, the sample of a streamed field) as a certified result;
- call the palette error of a 4EVER scene bounded: it is measured and reported;
- compare sizes that leave out side information, or results run under different limits;
- copy scene data into the repository: the 4EVER scenes have no licence (see [LICENSES/DATA-NOTICE.md](LICENSES/DATA-NOTICE.md)).

<a id="install"></a>
## Install

Python 3.10 or newer, on Linux, macOS or Windows. From the checkout:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

Extras: `'.[primitives]'` for 4EVER scenes (Pillow with WebP), `'.[reports]'` to build the paper (matplotlib). The command is `trajectory`; `python -m trajectory_agent` is the same program.

The budget that decides a result (working-memory accounting and deadlines) is enforced in the code and is the same everywhere, so a run decides the same way on every platform. The bytes of the archive also follow the linear-algebra library, because the bases are fitted in floating point before they are stored as integers: a 600-vertex test mesh gives 6,914 bytes with MKL and 6,897 with OpenBLAS, under NumPy 1.24 and 2.x alike, both within the same bound. Decoding is integer arithmetic and gives the same positions everywhere. Linux adds hard process limits around it (address space, CPU time, file size, one CPU). macOS and Windows offer only some of them: there the program installs what exists, says once which are missing, and records it in the run's evidence. The measurements of the report are from Linux; the other two platforms are covered by tests that hide those limits, and Windows has not been run natively. The author encoders and the GPU sorter are Linux programs.

<a id="run-directory"></a>
## What a run writes

`trajectory compress` writes the accepted archive (`-o`) and a run directory (`--output-dir`):

| File | Contents |
| --- | --- |
| `decision.json` | the selected method and its options; for 4EVER scenes, every candidate with its audit |
| `evidence.json` | every candidate tried, including failures (point-field and mesh workflows) |
| `summary.json` | final complete bytes, identities, coverage and audit result |
| `report.html` | the same, readable (streamed point fields) |
| `failure.json` | the error, when the run did not pass |

Inputs are C-order `.npy` arrays. `--times` and `--valid` are optional; births, retirement and visibility gaps are supported. `epsilon` bounds the Euclidean error of every observed position at its original time.

A worked example on a small generated field:

```bash
python scripts/make_example.py --output-dir example-data

trajectory compress example-data/tracks.npy \
  --times example-data/times.npy --valid example-data/valid.npy \
  --epsilon 0.005 --profile balanced \
  -o example.trc --output-dir runs/compress

trajectory decode example.trc -o restored.npy
```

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

`compress` works on six kinds of input, called scopes. `--scope` sets one explicitly; otherwise the inputs decide.

| Scope | Input | Chosen when | Default candidates |
| --- | --- | --- | --- |
| `trajectory` | a streamed point field | no other flag applies | `balanced`: native encoders, chosen on a pilot |
| `observed-field` | points with identities, labels, births or retirement | `--track-ids`, `--organ-labels`, `--decoder`, `--candidate`, `--objective` or `--plas-python` is given | `sparse`: four rows, no installed program |
| `mesh` | a fully visible fixed-topology mesh | `--triangles` is given | `sparse`: two staged pipelines, no installed program |
| `mesh-sequence` | a long mesh sequence in indexed temporal blocks | `--block-frames` or `--codec` is given | one named codec per run |
| `primitives` | a 4EVER `.4ever` scene of dynamic 4D ellipsoids | the input is a `.4ever` file | `fast`: one order, the bytes of the 4EVER compressor |
| `splats` | a dynamic 3D Gaussian scene: per-frame fields and a `.ply` point cloud | `--ply` is given | `balanced`: blocks of 30 and 60 frames |

To see what can run on your data before loading anything numerical:

```bash
trajectory capabilities --scope observed-field
trajectory capabilities --describe observed-field/sparse
trajectory capabilities --describe mesh-staged/portfolio
```

A profile is named `SCOPE/NAME`, and `selector_default` marks the one a selector runs when none is named. The catalogue has three scopes that are not values of `--scope`: `mesh-staged` holds the staged pipelines that a `mesh` run measures (its profiles are the values of `--pipelines`), and `reference` and `pilot` describe author encoders and experimental helpers, which have no selector of their own.

Each workflow keeps its own options; `trajectory compress --scope mesh --help` shows them. Every run takes explicit limits (`--memory-mib`, `--work-mib`, `--cpu-seconds`, `--wall-seconds`), and a limit is never raised to rescue a candidate.

<a id="python"></a>
### From Python

One call compresses in every scope, and another opens every file it writes:

```python
from trajectory_agent import compress, decode
from trajectory_common.budget import Budget

result = compress(X, epsilon=0.005, times=times, valid=valid)        # a streamed point field
result = compress(X, epsilon=0.5, valid=valid, track_ids=ids)        # an observed field
result = compress(X, epsilon=0.002, triangles=faces, times=times)    # a mesh
result = compress('scene.4ever', allow_reorder=True)                 # a 4EVER scene
result = compress(position, rotvec=rotvec, ply='point_cloud.ply', allow_reorder=True,
                  epsilon=dict(position=0.0014, rotvec=0.0087))      # a Gaussian scene
result.save('out.trc')                                               # a new path only
record = decode('out.trc')                                           # or decode(result.data)
```

`compress` chooses the scope from its inputs as `trajectory compress` does: a `.4ever` scene, then `ply` or `rotvec`, then `block_frames` or `codec`, then `triangles`, then identities, labels, `decoders`, `candidates` or `objective`, and otherwise a streamed point field. `scope_of(...)` says which it will be, and `scope=` names one. It runs that scope's selector, with the selector's defaults, and returns a `Result`:

| Member | Holds |
| --- | --- |
| `scope`, `selector` | the scope, and the function that ran (for example `trajectory_agent.staged_mesh.select_staged_mesh`) |
| `format` | `trc` (one archive or a tiled container), `trc-stream`, `mseq`, `4evs` or `tgs` |
| `data`, `size`, `sha256` | the complete file, every model, index and permutation included |
| `winner` | the accepted candidate; a tiled field or a mesh sequence lists one winner per tile or block as `label xN` |
| `max_error` | the largest error measured on the file decoded afresh; one number per bounded field for a Gaussian scene; `None` for a 4EVER scene, whose geometry is exact and whose palette error is in `audit` |
| `audit`, `plan` | the selector's own audit and plan, in that scope's saved format |
| `limits` | the workspace and wall time the selector received from `budget`; empty without one |

- A field above the observed-field selector's limits (8,192 tracks or 1,048,576 samples) and a mesh above 8,192 vertices (or 1,048,576 vertex samples) go to the tiled selector of the scope; a tile option (`tile_tracks`, `order`) chooses it too, and `tiled=True` or `False` decides it outright. A tiled mesh's `profile` is an observed-field profile, applied to every tile.
- For a mesh, `profile` names a staged profile (default `sparse`) or a native one (`balanced`, `quick`, `thorough`).
- Other options go to the selector by name. A name it does not take, or an input of another scope, is refused with the names it does take.
- `budget=Budget.start(max_work_bytes, wall=seconds)` sets the selector's workspace and deadline; without it each selector keeps its own. The budget is a ceiling: each selector receives the smaller of the budget and its own maximum (an observed field selects for at most 120 s, a mesh sequence's writer and reader admit 256 MiB), so a larger budget never fails where a smaller one passes, and `result.limits` says what it received. A tiled selector gives one tile half the workspace, up to 256 MiB. A budget too small for an input still fails, with the selector's error (a 4EVER scene states the workspace it needs). The pilot of a streamed point field has no deadline of its own: the stream checks it before each batch. The process limits that the command line installs (address space, CPU time, one CPU) are the caller's to set around a library call.
- A point field compressed from Python is the same stream, byte for byte, as `trajectory compress` with the same options writes.
- A point field without identities is streamed through the native encoders only. `scope='observed-field'` (or `track_ids=`) selects among the bases as well, and tiles a field above the selector's limits. On the 112,592 foreground tracks of a Dynamic 3D Gaussians scene at ε = 10⁻³ of its scale, the stream was 15.1 MB in 157 s and the tiled observed field 2.9 MB in 450 s ([the check on real inputs](docs/benchmarks/python-entry-real-data/summary.json)).
- A failure raises the selector's own error; where the selector keeps a plan, it travels as `error.plan`.

`decode` takes the bytes of a file or its path and reads its format from its first bytes: a native stream, one archive or a tiled container, or a mesh sequence decodes to a `Field` (positions, times and the members the file holds: visibility, identities, labels, triangles); a `.4evs` file to a `PrimitiveSet`; a `.tgs` file to a `SplatSequence`. An author encoder's archive needs `decoders={'mdz': PATH}`. Its `budget` defaults to 1 GiB and ten minutes. Decoding checks a file's integrity; it cannot audit against a source it does not have.

<a id="point-fields"></a>
### Point fields

The worked example of [what a run writes](#run-directory) is this workflow. It streams: a selection runs on a pilot of tracks, the field is then encoded in batches with the chosen method, and every batch is decoded and audited as it is written. The profiles `quick`, `balanced` and `thorough` are three finite lists of native encoders, not levels of optimality. `trajectory select` runs the pilot alone.

<a id="observed-fields"></a>
### Observed fields

Points that keep an identity, with births, retirement or gaps. Every candidate is measured on the complete field, so the winner is exact for the list.

```bash
trajectory compress tracks.npy --times times.npy --valid visible.npy \
  --track-ids ids.npy --epsilon 0.5 --output-dir observed.run

trajectory decode observed.run/archive.trc --output-dir decoded-observed
```

The default profile, `sparse`, has four rows: differences in time, polynomial pieces, and an integer linear base with sparse corrections in two row orders. The rank of the base is not a list of rows: it is [computed from the spectrum](#the-rank-of-the-base) of each group of tracks. `with-sparse` puts the author encoders beside them and needs their binaries (`--decoder mdz=/abs/path/mdz_transport --decoder hrtc=/abs/path/hrtc_binary_io`, repeated when decoding); `with-video` and `with-video-cuda` add the PLAS + HEVC route. `--profile fast` runs the one row `basis+sparse` and nothing else ([what that costs](#the-fast-profile)).

A field above the selector's limits (about a million point-frames) is cut into tiles of spatial neighbours, each a complete selection. [`compress`](#python) does this by itself; the selector is `trajectory_agent.tiled_field.select_tiled_field`:

```python
result = compress(X, epsilon=0.5, valid=valid, track_ids=ids)   # tiled above the limits
field = decode(result.data)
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

The default measures the two `sparse` pipelines: a linear base at the rank its spectrum asks for, and a fitted rig of 32 bones under a linear base of rank 64, each closed by sparse corrections. `--pipelines sparse-thorough` adds a rig of 64 bones, alone and under the linear base, for about 1.8 times the time. `--pipelines with-sparse --decoder mdz=/abs/path/mdz_transport` adds the six MDZ pipelines. `--pipelines fast` measures only the linear base with sparse corrections, in under half of the time ([what that costs](#the-fast-profile)). `--profile balanced` measures the older native mesh codecs instead and accepts float64.

From Python, [`compress`](#python) runs the staged pipelines (`trajectory_agent.staged_mesh.select_staged_mesh`). A mesh above 8,192 vertices is tiled instead (`trajectory_agent.tiled_mesh.select_tiled_mesh`): its vertices are cut into tiles, and its triangle list is stored once:

```python
result = compress(X, epsilon=0.002, triangles=triangles, times=times)
result = compress(X, epsilon=0.002, triangles=triangles, profile='quick')   # native codecs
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

<a id="4ever-scenes"></a>
### 4EVER scenes

A [4EVER](https://fhahlbohm.github.io/4ever) scene (Hahlbohm et al., 2026) is not a set of trajectories: each of its one to three million primitives is a 4D ellipsoid described by parameters (an fp16 mean, a temporal mean, two quaternions, four scales, a colour with opacity and spherical-harmonic codes), and its motion follows from them. The `primitives` scope writes such a scene as a `.4evs` file, which the 4EVER viewer streams and opens like the original. It needs Pillow with WebP (`python -m pip install -e '.[primitives]'`).

```bash
python scripts/make_primitive_example.py --output-dir primitive-example

trajectory compress primitive-example/scene.4ever --allow-reorder -o scene.4evs
trajectory inspect scene.4evs
trajectory decode scene.4evs -o restored.4ever
```

The example is a synthetic cloud of ellipsoids made for tests; the 4EVER scenes themselves are [on Hugging Face](https://huggingface.co/datasets/fhahlbohm/4ever) and are not in this repository.

What is kept and what is not:

- The header and every geometry code of every primitive are kept bit-exactly: means, temporal means, quaternions, scales, base colour and opacity. The one exception is `--position-bound` (below).
- The spherical-harmonic codes are replaced by the nearest entry of a k-means palette of `--palette-size` entries (65,536 by default), fitted once on the source; `--sh raw` keeps them exactly. The palette's error is measured and written into the plan, not bounded.
- The order of the primitives is not kept, so `--allow-reorder` is required. The 4EVER viewer's stochastic transparency takes its random samples in primitive order, so a reordered file renders with different sampling noise.
- Primitives are grouped into blocks by the segments of `--segment-frames` frames in which they are visible, so a player can start anywhere and fetch the rest as it plays.

`--position-bound D` lets each primitive's centre move by at most `D` in Euclidean distance: in scene units, or, with `--position-bound-unit smallest-axis`, as a fraction of the primitive's smallest spatial scale. Each fp16 coordinate is rounded to a nearby value with cleared low bits, which makes the image of low position bytes cheaper; the file is still `.4evs` version 1 and plays unchanged. The centre at any time is the stored mean plus a term of fields kept bit-exactly, so it moves by the same vector at every time. The run uses contract `primitives-fever4d-bounded-centres-v1`, and the audit checks every decoded centre against its source and its bound and reports the largest error.

```bash
trajectory compress scene.4ever --allow-reorder --position-bound 0.25 --position-bound-unit smallest-axis -o scene.4evs
```

The bound buys little. On Coffee Martini, where fp16 already spaces the centres about 0.001 apart, moving only the centres saved at most 4.4% of the archive, and the renders then differ from the original's at 45.1 dB; at 0.001 scene units it saved 0.9% at 59.1 dB ([measurements](docs/benchmarks/4ever-scenes/bounds/positions.csv)). With the default palette, which alone scores 38.2 dB, a quarter of the smallest scale gave 17.64 MB (2.2% less) at 37.9 dB, and 0.004 scene units gave 17.24 MB (4.4% less) at 37.5 dB ([runs](docs/benchmarks/4ever-scenes/bounds/summary.json)).

`--profile fast`, the default, is the one order of `compress_4ever.py` in the 4EVER repository and writes its bytes; a test pins the two together. `--profile thorough` also measures PLAS inside every aligned run of 4096 primitives and keeps whichever archive is smaller. Each candidate is decoded from its bytes, packed into the `.4ever` file the viewer reads, and compared with its source primitive by primitive, through the permutation the encoder wrote. Compressing Bike 1 (one million primitives) took 396 s on one core, 278 of them for the palette, at a peak of 1.0 GB resident memory. `--work-mib` (3072 by default) is checked against an estimate before anything runs (1.35 GB for Bike 1); on four scenes of one to three million primitives the estimate was 1.3 to 1.7 times the measured peak ([evidence](docs/benchmarks/4ever-scenes/memory/summary.json)). `--wall-seconds` defaults to an hour; one candidate on Face Paint 1, three million primitives, took 38 minutes with another run beside it, so give a scene that size more.

On the 17 scenes of the 4EVER release, this compressor turned 1,260.8 MB into 349.2 MB (3.61 times), at 35.0 to 44.0 dB PSNR against renders of the original files ([every scene](docs/benchmarks/4ever-scenes/scenes.csv)). On Coffee Martini, geometry and motion are 69% of the bytes and the palette 17%. Those runs used the 4EVER repository's script, which writes the same files; this repository has re-encoded one scene (Bike 1) to the identical file.

<a id="splat-sequences"></a>
### Splat sequences

A dynamic 3D Gaussian scene, such as a deformation-field model evaluated at every frame, is a set of Gaussians whose appearance is fixed and whose positions and rotations change. The `splats` scope writes it as a `.tgs` file: the appearance once, then one block of frames after another, each holding a [TEA tiled field](#observed-fields) for the positions and one for the rotation vectors of the Gaussians that move. The [TEA splat viewer](https://github.com/miya9756/tea-splat-viewer), a separate repository, plays the file in a browser by HTTP range requests, one block at a time, and decodes every sample bit for bit as `trajectory decode` does.

```bash
trajectory compress --scope splats fields/ --ply point_cloud.ply --allow-reorder \
    --epsilon-position 0.0014 --epsilon-rotvec 0.0087 -o scene.tgs
trajectory inspect scene.tgs
trajectory decode scene.tgs -o decoded/
```

`fields/` holds `position.npy` (Gaussians, frames, 3) and either `rotvec.npy` (Gaussians, frames, 3) or `rotation.npy` (Gaussians, frames, 4; unit quaternions w, x, y, z), all float32 and in the row order of `point_cloud.ply`, and optionally `times.npy`. Rotation vectors should be unwrapped along time (each the representative nearest the previous frame's), which keeps them smooth; quaternions are converted that way. Gaussians that also change size add `scale.npy` (Gaussians, frames, 3; the linear scale the renderer receives, whose sign it squares away), and then `--epsilon-scale` is required: the scales become a third block field, and the appearance no longer stores a log-scale codebook. Gaussians whose colour changes add `sh.npy` (Gaussians, frames, 1 + k, 3: the spherical-harmonic coefficients, the DC first, then the k higher coefficients of each colour channel in the order of the point cloud), and then `--epsilon-dc` is required: the DC (r, g, b) becomes a block field of its own, and the higher coefficients are held still at their time mean, in the palette. How far they depart from that mean is measured on every Gaussian and frame and reported as `sh_held` in `summary.json`; it is not bounded. With a DC bound of ε the displayed colour moves by at most 0.282 ε per channel from the DC alone.

What is kept and what is not:

- Every position is within `--epsilon-position` of its source in Euclidean distance, every rotation vector within `--epsilon-rotvec`, every scale within `--epsilon-scale` and every SH DC within `--epsilon-dc`, at every Gaussian and frame. The rotation vector's error bounds the rotation angle's; the audit measures both.
- A Gaussian whose position and rotation vector (and scale and DC, when the file has them) stay within half their bounds of the first frame is static: its first-frame state is stored once, on a grid of half the bound, and its blocks hold nothing.
- Rows are stored static first and then in Morton order of their first-frame position, so `--allow-reorder` is required. The permutation back to the source order is stored and counted, and `trajectory decode` writes the original order.
- The appearance is coded once and its error reported, not bounded: 256-entry codebooks for the log-scales and the base colour (each left out when its field moves), 8-bit opacity, and a k-means palette of the higher spherical-harmonic coefficients with a 16-bit label per Gaussian (one entry per about 24 Gaussians, 256 to 4,096, unless `--palette-size` says otherwise).
- Tiles are restricted to raw samples and the linear integer basis with sparse corrections; the encoder refuses anything else by name, so the browser decoder stays small.

The selection measures block lengths of 15, 30 and 60 frames (`--profile fast` measures 30, the default `balanced` 30 and 60, `thorough` all three) and keeps the smallest complete file that passed the audit. A longer block shares each basis across more frames but makes a player wait longer before the first frame.

### Decoding and playback

`trajectory decode` reads the format name from the file and looks it up in a fixed registry; a `.4evs` file decodes to the `.4ever` file it came from, in another primitive order. A `.tgs` file decodes to dense positions, rotation vectors, its clock and its appearance, in the original row order. An archive written by an author encoder needs that encoder's binary named again (`--decoder NAME=PATH`); archives of the default profiles need nothing. With `--output-dir` it writes `X.npy`, `times.npy` and `metadata.json`, plus visibility, identities, labels or triangles when the archive holds them.

```python
from trajectory_agent import decode

record = decode('example.trc')
```

### Viewing an archive

The viewer is a web page served by the same program on your own machine. It listens on `127.0.0.1` only and sends nothing anywhere.

```bash
trajectory player serve --archive-dir .
```

[archives/](archives/README.md) holds seven real archives to try it on (`--archive-dir archives`; they are stored with Git LFS). The command prints the address, `http://127.0.0.1:8766` unless `--port` names another. Open it in a browser and choose an archive from the list, which holds every `.trc` file of the directory, or use *Open file* for one that lies elsewhere. Stop the server with Ctrl+C.

The viewer opens every `.trc` archive this system writes, through the one decoder registry: a streamed point field packet by packet, and a mesh, a field with births or a tiled field as a whole. An archive that needs an author's program is reported, not decoded. A `.4evs` scene is rendered by the 4EVER viewer, and a `.tgs` scene by the TEA splat viewer, not by this one. A mesh shows its edges where both ends are displayed, and a labelled field is coloured by label. One view shows at most 1,024 tracks and 262,144 positions, sampled evenly over the tracks, at the original sample times.

To look at an archive without a server, export a preview and build it into one HTML file:

```bash
trajectory player export example.trc -o preview.tview
```

```bash
python scripts/build_player.py --output player-site --demo preview.tview --standalone preview.html
```

`preview.html` holds the page and the preview and opens by double-click. The `.tview` file alone also opens in the served page through *Open file*. A preview is a display copy in float32, not an archive.

A static web host can serve the page that `build_player.py --output` writes, with previews beside it: `index.html?preview=previews/garment.tview` opens one from the same site, and the page calls it a hosted preview. Adding `&embed=1` shows only the view and its playback bar, for a frame in another page, playing the whole sequence once in `&seconds=` (12 by default) unless the reader asks for reduced motion; the [home page](https://miya9756.github.io/trajectory-encoder-agent/) embeds the player this way. Keep the previews in the page's folder or below it: some hosts refuse a query that contains `../`. The [viewer Space](https://huggingface.co/spaces/Misong9756/trajectory-encoder-agent-viewer) of this project's Hugging Face dataset is built this way; its gallery also plays dynamic Gaussian scenes in the TEA splat viewer.

## How it works

Every scope goes through the same five parts:

| Part | Where | Role |
| --- | --- | --- |
| One record | [`trajectory_codec/field.py`](trajectory_codec/field.py) | `Field` holds positions, times, visibility and, when present, triangles, identities and labels; a 4EVER scene decodes to a [`PrimitiveSet`](trajectory_codec/primitive_set.py) instead |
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
- For 4EVER scenes the acceptance is per attribute: header and geometry bit-exact for every primitive (or, with `--position-bound`, each centre within the bound of its source), appearance codes exact or a stored palette entry, with the error reported. Reordering the primitives needs explicit permission.

Decoding without the source validates the archive's structure and identity. Only the encoder-side audit against the original data certifies the error bound. The bound covers positions at the original sample times; it says nothing about normals, velocities or motion between samples.

## Results

All numbers are complete archives that passed the audit on every observation. Rates are bits per observed position; raw float32 positions cost 96. The tolerance is `0.0005 ×` the diagonal of the first frame's bounding box, 0.05% of the object size (0.5 source units for GrowFields).

**The study: thirteen fields the system was developed on.**

| Dataset | Default selector, MB | bits | MDZ compositions with both bases, MB | Best published encoder alone, MB | Encode, s | Decode, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GrowFields (1 point field with births) | **0.038** | **1.29** | 0.080 | 0.141 (HRTC) | 3.3 | 0.08 |
| Cloth (6 meshes) | **2.239** | **3.40** | 3.285 | 4.403 (MDZ) | 90 | 0.93 |
| DeformingThings4D (6 meshes) | **0.593** | **1.87** | 0.918 | 2.539 (MDZ) | 36 | 0.77 |

`Default selector` is what `trajectory compress` runs when no profile is named. The comparison list is the strongest one built on a published encoder: the same bases followed by MDZ, plus HRTC for points; it takes 12.9, 103 and 66 s to encode. Encode time covers every candidate, a fresh decode and the audit, summed over the fields of a dataset on one CPU core.

![Rate against measured RMS error on the three datasets of the study.](paper/generated/rd_rms.png)

**Other data.**

| Source | Published candidates only | With both bases under MDZ | Sparse, ranks 16/32/64 | Default |
| --- | ---: | ---: | ---: | ---: |
| 16 new animated characters (DeformingThings4D) | 8.49 | 3.43 | 2.27 | 2.24 |
| 5 captured Gaussian scenes (Dynamic 3D Gaussians, 393,883 foreground centres) | 4.69 | 3.64 | 2.31 | 2.29 |
| 5 classic mesh animations (Sumner and Popović), cut into vertex ranges | 8.81 | 5.40 | 3.60 | 3.57 |
| the same five meshes sent whole through the tiled selector | – | – | 2.81 | 2.78 |
| 4 fluid trajectories (Water-3D) | 7.27 | 7.27 | 7.26 | 5.17 |

The first two columns were run once on data that was new to those lists, under plans fixed beforehand. The last two were run under the same rule on fields that had been used before, so they are weaker evidence; the paper's supplement lists, for every component, the fields it was designed on and those it was tested on. At this tolerance the computed rank matters most for the fluids; at the tightest one (`0.0001 ×` diagonal) it takes the new characters from 4.39 bits to 3.64 and the fluids from 13.4 to 10.9.

<a id="the-fast-profile"></a>
**The `fast` profile: one path, no choice.** `fast` holds the single row `basis+sparse` in both the observed-field and the staged-mesh scope: the linear base at its computed rank, with sparse corrections. It wins 154 of the 169 selections of the study on its own. Size is relative to the default selection of the same input, as a total over the fields of a source.

| Source | Size at strict tolerances | Worst single field or tile | Encode time, middle tolerance |
| --- | ---: | ---: | ---: |
| Cloth (6 meshes, the study) | 1.000 | 1.00 | 40 s against 90 s |
| DeformingThings4D (6 meshes, the study) | 1.03 to 1.05 | 1.17 | 16 s against 36 s |
| 17 test sequences of characters | 1.01 to 1.06 | 1.35 | 0.36 of the default's time |
| 19 further characters | 1.01 to 1.07 | 1.27 | not timed alone |
| 16 ranges of the classic meshes | 1.00 to 1.01 | 1.08 | not timed alone |
| GrowFields (1 field) | 1.00 to 1.01 | 1.01 | not timed alone |
| 5 Gaussian scenes, tiled | 1.01 to 1.02 | 1.07 | not timed alone |
| 4 fluid trajectories, tiled | 1.000 | 1.01 | not timed alone |

The two study rows were measured as their own series and the test sequences in one job per sequence; the others are read from the sizes the default selection recorded for this row on every input. Use `fast` when encoding time matters and a few percent do not; it is the wrong choice for a character whose motion a rig describes much better than a linear base (the 1.35). What the full list adds over it is the rig for skinned characters and the Morton order for point fields.

<a id="the-mesh-profiles"></a>
**The mesh default: two paths, a rig fitted quickly.** A mesh selection measures `basis+sparse` and `rig32+basis64+sparse`, and the bones of the rig are fitted on every fourth vertex (where at least 512 remain) before every vertex takes its bones and weights. On 17 DeformingThings4D sequences that no encoder had read before this list was fixed (136 selections, eight tolerances):

| Profile | Size against the default | Largest excess on one selection | Time against the default |
| --- | ---: | ---: | ---: |
| `fast` (one path) | +3.3% | +34.9% | 0.36 |
| `sparse` (default, two paths) | 0 | 0 | 1.00 |
| `sparse-thorough` (four paths) | 0.0% | 0.0% | 1.79 |
| four paths with rigs fitted on all vertices (the earlier default) | −0.5% | +8.3% | 3.16 |

The earlier default is half a percent smaller at three times the time; on 10 of the 136 selections the quick fit is the smaller one. `sparse-thorough` writes the same archives as the default on these sequences and is 0.1% smaller on the fields the list was chosen on. Choosing the path from an estimate instead of encoding it was measured and dropped: the estimate needs the fitted rig, which is most of the cost ([ROADMAP.md](ROADMAP.md)).

## Conclusions

- **One path wins most selections, once its rank is computed.** With published encoders and compositions of them on the list, eight different candidates won across the 169 selections of the study, none in a majority, and the choice was worth a factor of up to 2.9 between datasets. With sparse corrections and the linear base at three fixed ranks, seven won. With the rank computed from the spectrum, the linear base with sparse corrections wins 154 of 169: every garment at every tolerance. What the loop still decides is a rig for skinned characters (12 selections) and the order of a point field (3).
- **A choice on the list can turn out to be a parameter.** The three rows at rank 16, 32 and 64 were three samples of a quantity that runs from 1 to 384 on this data. Computing it made the list shorter and faster and the archives smaller: cloth went from 4.11 bits to 3.40, and fluid particles, which we had recorded as out of reach of any base, from 7.26 to 5.17.
- **What is on the list matters more than refining one member.** Optimal breakpoints, shared breakpoints, lossy video, a per-tile choice of motion model and two learned components each moved a result by a few percent or made it worse. Three added stage values (the linear base, the fitted rig, sparse corrections) each cut archives by a sixth to a half where they fit.
- **A hard bound rewards storing nothing.** Under a bound on the worst point, a sample the base already places within `epsilon` needs no bits. On animated characters at the middle tolerance that is 99% of the samples, and on cloth 87%.
- **The default no longer needs anyone else's binary.** The self-contained lists produce 47%, 68% and 65% of the bytes of the MDZ compositions on the three datasets, are smaller than them in every one of the 169 cases, and decode on any machine to the same bits.
- **Where it does not help is recorded.** At the tightest tolerance (`0.0001 ×` diagonal) on Gaussian scenes most samples need a correction, and a `with-sparse` list that kept the MDZ rows beside sparse rows of fixed rank was 1.8% smaller than the default. The rank estimate is an estimate: 5 of the 169 study selections and 14 of 280 selections on further meshes are larger than with three fixed ranks, by 0.6% and 2.0% at most. Fluids remain the most expensive data here at every strict tolerance. Lossy video fails the bound on the worst point by an order of magnitude.
- **Selection is affordable.** The default selectors take 1,372 core-seconds for the 169 selections of the study, where the MDZ compositions take 2,247 and four paths with fully fitted rigs took 4,152: about 15 s for a garment of 3,600 vertices and 240 frames and 6 s for a character, on one core. A garment decodes in 0.15 s. The rig is what costs time, and fitting its bones on a quarter of the vertices keeps all but half a percent of what it wins. This is still an encode-once tool.

<a id="what-is-next"></a>
## What is next

1. **The rest of a dynamic Gaussian scene.** Positions with births and retirement are one attribute. For 4EVER scenes every attribute is now stored ([4EVER scenes](#4ever-scenes)); geometry is exact unless the caller bounds the centres, and the appearance is lossy. Two measurements narrow what is next. A bound on the centres buys at most a few percent (above). A palette with sparse corrections cannot bound the appearance error cheaply: under the worst-direction bound the palette's median primitive is already 37/255 off, so nearly every primitive would need a correction and the corrections cost about as much as exact SH ([measurements](docs/benchmarks/4ever-scenes/bounds/appearance.json)). The gap worth closing is in appearance quality, 38.2 dB with the palette against 55.2 dB with exact SH on Coffee Martini, together with evaluation by rendered image quality. This is the route by which the tool becomes a module of a dynamic Gaussian system.
2. **The other choices that may be parameters.** The rank of the base above a rig is still fixed at 64 and the bone count at 32. Whether a rig lies under the base is decided by encoding both: an estimate can make that choice (within 0.25% of the best of four paths), but only from the fitted rig, so it saves nothing. A statistic that says "no rig here" before any fit would halve the time on cloth.
3. **Contract questions that are worth bytes.** If the consumer does not need the triangle list in its original order, 16 to 22 bits per triangle become about 2 to 4. If the rows of a Gaussian field may be reordered, the stored row placement (7 to 8% of a tile) disappears. Both are decisions for the caller, not the codec.
4. **Selection time.** The sparse rows are Python and NumPy; the rig fit and the level-19 entropy coding of every coefficient step dominate, and a tile is allowed 120 s of which the slowest measured tile used 52. The profile `fast` answers this for a caller who accepts one path. What remains is a compiled inner loop, one decomposition shared between the rows that differ only in order, and a path that stops as soon as it cannot win.
5. **Models shared across tiles.** A large field stores one base per tile. A rig or a basis shared by the whole field is the obvious next stage value.
6. **Fluids.** A base of rank 128 to 256 on a tile of 600 particles is a transform, not a model of the motion. A candidate built on neighbourhood prediction is still the missing row.
7. **Stronger evidence.** The default list is tested on sequences nothing had read, but they are new motions of known characters. Still missing: a test of the sparse coder and of the rank estimate on data that is new when it runs, held-out cloth, new characters, and a comparison with published animated-mesh rates in the error measure of that literature.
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

Tests, each module in its own process under the limits given:

```bash
python scripts/run_tests.py --memory-mib 2048 --cpu-seconds 240
```

The suite is written for Linux. On macOS it runs, but 11 modules fail because their tests install Linux process limits in their own child processes or need CUDA. Set `TMPDIR` to a folder whose path has no symlinks, because the archive commands refuse such paths and macOS keeps its temporary folder under one.

## More

- [README.md](README.md): the short introduction for people.
- [AGENTS.md](AGENTS.md): rules for changing the code, and the test commands.
- [ROADMAP.md](ROADMAP.md): the development record and the open directions.
- [Selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md): the selection procedure as a skill, with the per-scope notes.
- [Source provenance](SOURCE_PROVENANCE.json): extraction history and attribution. The published encoders keep their references; see the paper's bibliography.
- [Third-party data](LICENSES/DATA-NOTICE.md): which data the repository contains, under which licence, and whom to credit. The only third-party geometry in the repository is seven archives under [archives/](archives/README.md), from data under CC BY 4.0; every other dataset is measured, not included.

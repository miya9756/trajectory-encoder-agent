# Trajectory Encoder Agent

**A bounded compressor for dense trajectories and meshes.** Give it positions `X[tracks, frames, xyz]` and a maximum error `epsilon`. It tries a fixed list of candidate encoders, freshly decodes each result, checks every original observation against `epsilon`, and keeps the smallest complete archive that passes. Decoding needs only the archive.

Ordinary encoders are deterministic CPU software. No hosted model or API key is used. Optional author codecs and the PLAS + HEVC video route need their own pinned binaries, and PLAS sorting needs CUDA.

[Cookbook: HTML](docs/cookbook/report.html) · [PDF](docs/cookbook/report.pdf) · [Source](docs/cookbook/report.md) · [Architecture map](ARCHITECTURE.md) · [Evidence index](docs/evidence.md)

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

## The command line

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

`compress` works on four kinds of input, called scopes:

| Scope | Input | Chosen when |
| --- | --- | --- |
| `trajectory` | a streamed point field | no other flag applies |
| `observed-field` | points with identities, labels, births or retirement; can compare author codecs | `--track-ids`, `--organ-labels`, `--decoder`, `--candidate`, `--objective` or `--plas-python` is given |
| `mesh` | a fully visible fixed-topology mesh | `--triangles` is given |
| `mesh-sequence` | a long mesh sequence in indexed temporal blocks | `--block-frames` or `--codec` is given |

`--scope` sets the scope explicitly. `decode` and `inspect` read the file's leading bytes to pick the format. Each workflow keeps its own options; `trajectory compress --scope mesh --help` shows them.

To see what can run on your data before loading anything numerical:

```bash
trajectory capabilities --scope trajectory
trajectory capabilities --describe trajectory/balanced
```

The cookbook has a recipe for each task: [choose a workflow](docs/cookbook/report.html#recipes) · [decode](docs/cookbook/report.html#archive-decoding) · [mesh sequences](docs/cookbook/report.html#mesh-sequences) · [playback](docs/cookbook/report.html#playback) · [add a codec](docs/cookbook/report.html#extension).

## How it works

Every scope goes through the same five parts:

| Part | Where | Role |
| --- | --- | --- |
| One record | [`trajectory_codec/field.py`](trajectory_codec/field.py) | `Field` holds positions, times, visibility and, when present, triangles, identities and labels |
| One catalogue | [`trajectory_common/catalogue.py`](trajectory_common/catalogue.py) | the candidates and profiles of every scope, as plain data |
| One adapter | [`trajectory_agent/candidates.py`](trajectory_agent/candidates.py) | runs any catalogue row on a field, calling the matching codec |
| One search loop | [`trajectory_agent/candidate_search.py`](trajectory_agent/candidate_search.py) | measures the candidates in order and keeps the smallest passing result |
| One decoder registry | [`trajectory_common/archive_registry.py`](trajectory_common/archive_registry.py) | maps an archive's format name to one product decoder |

The codecs themselves live in `trajectory_codec`, grouped as `native`, `mesh`, `author` and `video`. `benchmarks` holds the single rate-distortion driver that produced the results below.

![Encoding, selection, archive and source-free decoding.](docs/benchmarks/unified-current/assets/architecture-overview.png)

[ARCHITECTURE.md](ARCHITECTURE.md) maps every module and says where to make a change.

## What is guaranteed

- Every candidate is decoded from its serialized bytes and every original observed position is checked against `epsilon` before it can win.
- A failed, partial or timed-out candidate is recorded as evidence and never wins.
- Sizes count the complete archive: models, indices, identities, permutations and all decoder side information.
- Identities, clocks, dtype, visibility and mesh topology are returned unchanged. Dropping observations requires explicit permission and is accounted separately.
- Each run has explicit limits on CPU, threads, memory, workspace and wall time. A limit is never raised to rescue a candidate.
- Archive bytes never choose a module or an executable. Decoders come from the fixed registry and from binaries the caller names.

Decoding without the source validates the archive's structure and identity. Only the encoder-side audit against the original data certifies the error bound.

## Results

Thirteen complete fields: one GrowFields bake, six cloth fields and six DeformingThings4D fields. The study runs **1,021 full-field cases** and produces **201 dataset/setting points**. The refactored code reproduces all 201 points exactly.

| Dataset | Method | Complete MB | RMS (%D0) | Verified E (s) | Cold D (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| GrowFields | **★ Current selector** | 0.139 | 0.2626 | 10.27 | 0.414 |
| GrowFields | PLAS + HEVC byte planes · v4 | 0.239 | 0.2824 | 4.77 | 0.362 |
| Cloth | **★ Current selector** | 3.351 | 0.0285 | 25.66 | 1.613 |
| Cloth | PLAS + HEVC byte planes · v4 | 4.758 | 0.0286 | 42.28 | 3.440 |
| DeformingThings4D | **★ Current selector** | 2.360 | 0.0281 | 19.94 | 0.739 |
| DeformingThings4D | PLAS + HEVC byte planes · v4 | 4.176 | 0.0277 | 35.53 | 2.805 |

These rows are the middle error ceiling: 0.5 source units for GrowFields and 0.0005 × the initial-frame diagonal for each mesh field. MB is decimal and includes all side information. E covers selection, encoding and the fresh audit; D is source-free decoding. Times are from the published run.

![Rate versus actual RMS for GrowFields, cloth and DeformingThings4D.](docs/benchmarks/unified-current/assets/rd-unified-overview.png)

★ marks the selector. Lines join measured settings only. Eight-bit PLAS + HEVC reaches low rates on average error but has large error tails; the [current study](docs/benchmarks/unified-current/index.html) shows the worst-error view, every point, the timing boundaries and provenance.

## Scope and limits

- This is a practical encoding and selection system built from established methods, which keep their references. It does not claim a new compression principle.
- On the tested fields, the choice of representation and encoder matters more than more elaborate knot allocation.
- The fields above were used during development, so they are not held-out data.
- Validation covers trajectories and meshes. The longer-term aim is a component for dynamic Gaussian compression (positions, persistent identities, births and retirement); a complete Gaussian codec and rendered-quality evaluation are future work.

## More

- [AGENTS.md](AGENTS.md): rules for changing the code, and the test commands.
- [Selection skill](.agents/skills/choose-trajectory-encoder/SKILL.md): for an external coding agent driving a selection.
- [Source provenance](SOURCE_PROVENANCE.json) and the cookbook's [references](docs/cookbook/report.html#references): attribution, dependency requirements and the optional CUDA and video recipes.

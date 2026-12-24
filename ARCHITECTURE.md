# Architecture map

Read this first to find where something lives. Rules for changing the code are in
[AGENTS.md](AGENTS.md); usage is in the [agent README](README.agent.md), and methods and
measurements are in the [paper](paper/trajectory-encoder-agent.pdf).

## What the system does

It compresses dense trajectories `X[tracks, frames, xyz]` under a maximum Euclidean
error `epsilon`. An encoder is chosen by measurement: a finite list of candidates is
encoded, each result is freshly decoded and audited against the original
observations, and the smallest complete passing archive wins. Decoding needs only
the archive (and, for author codecs, a trusted decoder binary).

One scope is not a field of positions: `primitives` takes a 4EVER scene, a set of
parametric 4D ellipsoids, and writes it as a streamable `.4evs` archive. Its
acceptance is per attribute (geometry bit-exact, appearance exact or a stored
palette entry) instead of `epsilon`, and its record is a `PrimitiveSet`, not a
`Field`. It shares the loop, the catalogue, the adapter, the registry and the
limits; only what one candidate is and how it is audited are its own.

`splats` takes a dynamic 3D Gaussian scene (dense positions and rotations, and
optionally scales and base colours, of Gaussians with an otherwise fixed appearance) and writes a `.tgs`
file: the appearance and the static Gaussians once, then one block of frames
after another, each a tiled field per moving attribute. Positions, rotations and
scales are bounded by `epsilon`; the appearance is coded once and its error
reported. It reuses the tiled field's tile archives, restricted to two tile
kinds so that the browser decoder of the TEA splat viewer stays small.

```
source arrays ─► selector (trajectory_agent) ─► candidate encoders (trajectory_codec)
                      │                               │
                      │   fresh decode + audit  ◄─────┘
                      ▼
                 archive bytes ─► decoder registry (trajectory_common) ─► typed record
```

## Packages

| Package | Role |
| --- | --- |
| `trajectory_common` | Static tables and shared runtime. No numerical imports at module import time. |
| `trajectory_codec` | Representations, packet formats and source-free decoders. |
| `trajectory_agent` | Selection loops, file workflows, CLIs, the one Python call of each direction (`compress`, `decode`) and the local player, which opens every archive through the decoder registry (`player.py`, `player_fields.py`). |
| `benchmarks` | One rate-distortion driver: `rd_study` (controller) runs every series through `rd_worker` (one supervised case) and `field_audit`. Also holds the build sources for the pinned author binaries. |
| `scripts` | Example data, the offline build of the player page and of the home page (`build_site.py`), data preparation (the cloth meshes, the GrowFields field of the study), the test runner. |
| `tests` | One module per product or study module; run with `scripts/run_tests.py`. |
| `site` | The home page's template, style and list of interactive results. `build_site.py` fills it from the paper, `archives/manifest.json` and `docs/benchmarks`, so no number on it is typed by hand; `.github/workflows/pages.yml` publishes it on GitHub Pages at each push to `master`. |

## The router: two static tables

Both are plain data in `trajectory_common` and import no codec.

- **Decode:** [archive_registry.py](trajectory_common/archive_registry.py). An archive
  names a format `kind`; `decoder_route(metadata, scope=...)` maps it to one product
  decoder. Archive bytes never choose a module or executable.
- **Describe:** [capabilities.py](trajectory_common/capabilities.py). Capability cards
  say what each method accepts, its options, entry point and dependencies. A card
  does not make a route executable. The candidates and profiles of every scope
  live in one table, [catalogue.py](trajectory_common/catalogue.py); the cards and
  the selectors both read it.

Native packet methods have one more table, `NATIVE_METHODS` in
[api.py](trajectory_codec/api.py): method name → backend module and which shared
budgets its `encode`/`decode` receive.

## The loop: one search for every scope

[candidate_search.py](trajectory_agent/candidate_search.py) `search` is the only
selection loop. It measures an ordered finite candidate list and keeps the
smallest passing complete result. Its rules hold for every scope: any exception
fails only that candidate, a failed candidate is recorded and never wins, byte
ties keep the earlier candidate, a timeout ends the search only when there is no
deadline or the deadline has passed, and the rows measured so far always travel
with a failure as evidence.

[candidates.py](trajectory_agent/candidates.py) `encode(row, field, epsilon, ...)`
is the only place a catalogue row meets an encoder; `unavailable` says why a row
cannot run (missing binary, wrong dtype) without running it.

Each scope supplies only how one candidate is measured and how its plan is
written:

| Scope | Selector | Measures | Returns |
| --- | --- | --- | --- |
| `trajectory` (points, streaming) | [selection.py](trajectory_agent/selection.py) `select_encoder` | sampled pilot tiles | a plan; [cli.py](trajectory_agent/cli.py) then streams and audits every batch with the same `audit_packet` check |
| `mesh` (fully visible, fixed topology) | [mesh.py](trajectory_agent/mesh.py) `select_mesh_encoder` | the complete mesh | archive bytes and plan |
| `observed-field` (births, retirement, gaps) | [observed.py](trajectory_agent/observed.py) `select_field_encoder` | the complete field | archive bytes and plan |
| `observed-field`, above the selector's limits | [tiled_field.py](trajectory_agent/tiled_field.py) `select_tiled_field` | spatial tiles, each one complete `select_field_encoder` run | one container of the tile archives and plan |
| `mesh-staged` (a complete mesh through staged pipelines) | [staged_mesh.py](trajectory_agent/staged_mesh.py) `select_staged_mesh` | every requested pipeline on the complete mesh, each decoded through the public decoder and audited | archive bytes and plan |
| a mesh above the selector's limits | [tiled_mesh.py](trajectory_agent/tiled_mesh.py) `select_tiled_mesh` | the vertices as a tiled observed field; the triangle list once, in the compact packet | one container of the tiled field and the triangle packet, and plan |
| `mesh-sequence` (long sequences) | [mesh_sequence.py](trajectory_agent/mesh_sequence.py) `compress_file` | bounded temporal blocks, each one mesh candidate or the mesh selector | indexed sequence file |
| `primitives` (a 4EVER scene) | [primitives.py](trajectory_agent/primitives.py) `select_primitive_encoder` | every requested order on the complete scene, after the shared palette and lifespan blocks; each decoded and audited on every primitive | `.4evs` bytes and plan |
| `splats` (a dynamic 3D Gaussian scene) | [splats.py](trajectory_agent/splats.py) `select_splat_encoder` | every requested block length on the complete scene, after the shared reference; each file decoded afresh and audited on every Gaussian and frame | `.tgs` bytes and plan |

The mesh and observed-field selectors charge the retained incumbent to the
workspace and freshly decode and audit the winner once more before returning it.
The plans of different scopes are different saved formats and are not interchangeable.

From Python, [entry.py](trajectory_agent/entry.py) `compress` is the one call
in front of this table. `scope_of` picks the scope from the inputs by the rules
of the command line (`main.compress_scope`). `compress` then chooses the row,
taking the tiled selector above a selector's limits and a native mesh profile by
its name, passes the caller's options to it by name, and wraps the bytes and the
plan in a `Result`. A `Budget` reaches the selector as a ceiling, never more
than that selector admits. It adds no candidate and changes no default; a point field
goes through the stream writer the command line uses
([point_stream.py](trajectory_agent/point_stream.py)), so both write the same bytes.

[decoding.py](trajectory_agent/decoding.py) `decode` opens every file by its
leading bytes: native streams, indexed mesh sequences
(`trajectory_codec/mesh/mesh_sequence.py`), `.4evs` scenes
(`trajectory_codec/primitives/stream_archive.py`) and `.tgs` scenes
(`trajectory_codec/splats/archive.py`) have their own readers; everything else
goes to [archive.py](trajectory_agent/archive.py) `decode_archive`. Tiled fields
and tiled meshes are containers of archives with registry routes of their own
(`container=True`): `decode_archive` sends them to `tiled_field.decode_tiled_field`
and `tiled_mesh.decode_tiled_mesh`, which decode each tile through
`decode_archive` again under one shared deadline, so the player and
`trajectory decode` open them too. The command line keeps its file readers
(`trajectory_codec/cli.py` for streams).

## `trajectory_codec` layout

| Location | Contents | Public shape |
| --- | --- | --- |
| top level | `api` (native packet encode/decode/audit), `container` (checksummed array packets and the one header parser: `frame`, `parse`, `describe`, `layout`), `search` (request-local reuse ledger), `coverage` (optional track dropping), `observed_archive` (native archive with row identities), `sparse_archive` (an exact base with sparse corrections, for observed fields and meshes), `visibility` (rows grouped by observed interval), `integer_planes` (the integer layout of the compact side-information packets), `row_prediction` (integer rows predicted from earlier rows: mesh neighbours, or the nearest rows in columns already decoded), `archive_envelope` (optional lossless compaction), `cli` | `api.encode(X, times, valid, epsilon, method=...) -> bytes`, `api.decode(bytes) -> Field` |
| `native/` | Predictive, temporal polynomial, transform, spatial and grouped backends, plus their shared kernels | `encode(X, times, valid, epsilon, method=..., **options) -> (arrays, details)`, `decode(arrays, details, times, valid) -> positions`; called only through `api` |
| `mesh/` | Mesh archives, mesh-graph codec, exact topology identity and its transports, the triangle packet (`topology_packet`: legacy or compact, always exact and in order), mesh metrics, indexed sequences | `pack_mesh`/`unpack_mesh -> Field`; `mesh_identity.finalize` is the public mesh acceptance |
| `author/` | Adapters around pinned external codecs (MDZ, HRTC, PFPL, SPERR, Mix-Piece) and their compositions | `encode_candidate(...) -> (bytes, metrics)`, `decode_archive(bytes, binary=...) -> Field` |
| `video/` | PLAS grid ordering (CPU port and bounded CUDA helper) and HEVC plane codecs, unified grid formats | `encode(...) -> (bytes, metrics)`, `decode_archive(bytes, binary=ffmpeg)` |
| `primitives/` | 4EVER scenes: the `.4ever` file (`fever4d`), the SH palette, orders, byte planes as lossless WebP, lifespan blocks, centres within an optional bound (`bounded_positions`), the `.4evs` archive and its audit; byte-compatible with `viewer/compress_4ever.py` of the 4EVER repository when no bound is given | `stream_archive.prepare(bytes, position_bound=None) -> Prepared`, `encode(prepared, order=...) -> (bytes, metrics)`, `decode_archive(bytes) -> PrimitiveSet`, `audit.audit(prepared, record, permutation)` |
| `splats/` | Dynamic 3D Gaussian scenes: the `.tgs` container (`container`: the index and checksummed parts), the static rule and row order (`rows`), the appearance, row order and static state stored once (`reference`), the block fields as restricted tile archives (`tiles`), the canonical 3DGS PLY (`ply`), the reader (`archive`) and the audit; version 1 is decoded bit for bit by the TEA splat viewer | `archive.decode_archive(bytes) -> SplatSequence`, `audit.audit(bytes, position, rotvec, ply, scale=None, dc=None, rest=None)` |

### Stages inside the native tile backends

Five native backends (`affine_field`, `control_field`, `spatial_basis`,
`spatial_anchors`, `rigid_groups`) are the same codec with a different model:
cut the tracks into tiles of spatial neighbours, and code each tile as a
prediction plus a bounded correction. Their common steps exist once:

| Stage | Where | What it does |
| --- | --- | --- |
| tile | `hybrid_common.spatial_order`, `pack_blocks`, `stages.tiles`, `stages.decode_tiles` | order tracks, cut and reassemble tiles |
| seed | `hybrid_common.encode_seeds` / `decode_seeds` | one stored reference position per track |
| predict | each backend's own function of its serialized arrays | the model; the only part that differs |
| correct | `stages.correct` / `stages.restore` over `hybrid_common.encode_residual` | bounded residual to the decoded prediction |
| check | `stages.reread`, `stages.within` | decode the model before use; test the decoded tile against `epsilon` |

A backend proposes models for a tile, closes each with `stages.correct`, and
keeps the smallest. To add a model, write its `predict` and its proposals; do
not copy the other steps. Packet bytes are unchanged by this split.

### Stages of the author compositions

A composition around an author coder is a path through four kinds of stage.
Each kind has one home, and a pipeline is named by its path,
`morton+rig64+basis64+mdz`:

| Stage | Values | Where | Contract |
| --- | --- | --- | --- |
| order | `given`, `morton` | `native/ordering.py`; the permutation is stored and counted | changes no value, only which rows are neighbours |
| base (a stack) | `lattice`; `basis` (a linear base at a computed rank, sparse coder only); `basis16/32/64`; `rig16..128` (bones fitted on every fourth vertex of a large field, weights for all); a rig followed by `basis64` | `native/motion_model.py`, `native/integer_basis.py`, `native/integer_rig.py`, stacked by `native/layered_base.py` | serialized, decoded, and only then subtracted; promises no error bound; the integer bases decode bit-identically everywhere |
| base storage | the rank of `basis`, from 1 to 512: the one whose estimated model and corrections are smallest, read from one decomposition of the field before anything is encoded and stored in the model ([spectrum_rank.py](trajectory_codec/native/spectrum_rank.py)); the coefficient step of the linear base (1 to 6 tolerances, sparse coder only); its coefficients as they are or as what is left after predicting each row from earlier rows: the four nearest in the three leading coefficients, a graph the decoder rebuilds, or on a mesh the neighbours along the triangles | `native/integer_basis.py`, [row_prediction.py](trajectory_codec/row_prediction.py), chosen in [sparse_archive.py](trajectory_codec/sparse_archive.py) | not a catalogue axis: every row settles these inside itself (the rank by an estimate, the others by measured bytes); the stored integers, and so the base, are the same under either coefficient storage |
| residual coder | `mdz`: every coordinate of what the bases leave, through the pinned author coder. `sparse`: an integer correction only for the samples the bases leave outside `epsilon` | `author/reference_mdz.py`; [sparse_archive.py](trajectory_codec/sparse_archive.py) | closes the remainder within `epsilon`; `sparse` needs an exact base, tests the float32 value the decoder will form, and needs no external program |
| side information | triangles `legacy` or `compact`; row identities and routes `legacy` or `compact`; the rows of each tile (as each tile's rows or as the tile of each row); clock | `mesh/topology_packet.py`, `author/observed_identity.py`, `trajectory_agent/tiled_field.py`, all on `integer_planes.py` | exact; default identities of a tiled field are stored once, as the row placement |
| partition | whole field; visibility intervals; tiles in `morton` or `given` order | `trajectory_agent/tiled_field.py`, `trajectory_agent/tiled_mesh.py` | every part is one complete selection; a mesh's triangles are never cut |

The axes and the rows they generate are data in
[catalogue.py](trajectory_common/catalogue.py) (`STAGE_ORDERS`, `STAGE_BASES`,
`STAGE_COMPUTED_BASES`, `STAGE_RESIDUALS`): every order meets every base stack under each residual
coder that admits it, in the `mesh-staged` scope and, for the sparse coder, in
the `observed-field` scope. A profile is a choice of at most twelve rows; the
self-contained profiles are derived from their `with-sparse` parents by
dropping the rows that need an installed program (`sparse` and `sparse-rig`
for observed fields, `sparse-thorough` for staged meshes); the staged `sparse`
is the first two of those rows, and `fast` is the one row `FAST_PATH` in both
scopes. `DEFAULT_PROFILES` names the
profile each selector runs when the caller names none: `sparse` for observed
fields and staged meshes (`sparse-rig` for the tiles of a large mesh), so the
shipped selection writes and reads its archives with no installed program.
`candidates.staged_member` maps a path to the module that realizes it: one of
the four MDZ compositions (`reference_mdz`, `reference_mdz_ordered`,
`reference_mdz_models`, `reference_mdz_ordered_models`) or `sparse_archive`,
which is one format for meshes and observed fields. The archive formats are
those modules'. The
staged selector runs the rows in the one search loop and shares, through one
bounded per-selection cache, what pipelines have in common: the Morton order,
the triangle packet and a rig that several stacks start with. The
observed-field selector uses the same cache for sparse rows on one rig.

`author/reference_mdz_pipeline.py` is the earlier nested selector over six of
these pipelines, with its own early pruning. It is kept because the earlier
recorded studies ran through it; with `topology_storage='legacy'` the staged
selector's `six` profile returns the same bytes. The study driver
(`benchmarks/rd_study.py`) now measures the staged selector with its default
profile. Point fields use the same order and base
stages inside each visibility interval (`author/reference_observed_mdz.py`).

Every decoder of positions returns one record, [`Field`](trajectory_codec/field.py): positions and
times, plus the optional members the archive carries (`valid`, `triangles`,
`track_ids`, `labels`, and the two coverage members). `Field.scope` is `points`,
`mesh` or `observed`. A decoder never invents a member the archive does not hold.
A `.4evs` scene decodes to a [`PrimitiveSet`](trajectory_codec/primitive_set.py):
the header, one integer row per primitive and the SH codes, in archive order.

## `trajectory_common` layout

| Module | Purpose |
| --- | --- |
| `archive_registry`, `capabilities`, `contracts`, `*_policies` | The static tables above and the observation contracts |
| `validation` | Hex identity, SHA-256 and bounded-integer checks |
| `budget` | The one workspace default and bounds (`work_bytes`), and `Budget` (workspace, wall deadline, threads) |
| `reference_runtime`, `reference_exec`, `reference_transport`, `reference_encoding` | Bounded launch of author binaries, shared mesh framing, acceptance and work reuse |
| `experiment_runtime`, `study_runtime` | Process limits and provenance helpers for supervised workers and studies |
| `source_inventory` | Recursive source fingerprints recorded with every measurement |
| `npy_io`, `publication` | Bounded NPY reading and atomic output publication |

<a id="where-to-change-things"></a>
## Where to change things

| Task | Start here |
| --- | --- |
| Add a native method | new module in `trajectory_codec/native/`, one `NATIVE_METHODS` entry, a capability card; a tile model reuses `native/stages.py` |
| Add a base under an author correction | exact-integer model in `trajectory_codec/native/` (`integer_basis`, `integer_rig`, `layered_base`), then a profile in `author/reference_mdz_models.py` (meshes) or `author/reference_observed_mdz.py` (point fields, per visibility interval), then its stack in `catalogue.STAGE_BASES`: the staged rows with and without each order follow |
| Add an order or a residual coder to the staged pipelines | the axis in `catalogue.py`, its case in `candidates.staged_member` |
| Add an author or archive format | adapter in `trajectory_codec/author/` using `reference_runtime` and `mesh_identity.encode_public`, then a `DecoderRoute` |
| Change which candidates a profile tries | `trajectory_common/catalogue.py` |
| Change selection behaviour | shared rules in `candidate_search.py`; what one scope measures in its selector above |
| Change how a candidate is encoded | `trajectory_agent/candidates.py` |
| Change the 4EVER codec or add an order of the primitives | `trajectory_codec/primitives/`, the order in `ordering.py` and `catalogue.PRIMITIVE_ORDERS`; a new format is a new `.4evs` version, and `fast` must keep writing the bytes of the 4EVER repository's `compress_4ever.py` (`tests/test_primitives_codec.py`) |
| Change the splat-sequence codec | `trajectory_codec/splats/` and the selector `trajectory_agent/splats.py`; a change to the bytes of an existing file is a new `.tgs` version (an optional block field, such as `scale` or `dc`, leaves the files without it byte for byte as they were, and older readers refuse it by its name), and the TEA splat viewer must decode it bit for bit (`tests/test_splats_selector.py` runs the viewer's decoder when `TEA_SPLAT_VIEWER_DIR` is set) |
| Change the Python call | [entry.py](trajectory_agent/entry.py) (`compress`, `scope_of`, one function per scope) and [decoding.py](trajectory_agent/decoding.py) (`decode`, one reader per magic); a new scope needs its case in both and in `main.compress_scope` |
| Change the command line | [main.py](trajectory_agent/main.py) routes `trajectory <command>` to a workflow: `cli.py` (points), `mesh.py`, `mesh_sequence.py`, `observed_cli.py`, `primitives_cli.py` (4EVER scenes, by file magic), `splats_cli.py` (splat sequences, by file magic), `archive_cli.py`, `player.py`, `trajectory_codec/cli.py` (streams) |

## What not to read by default

`docs/` is about 190 MB of recorded evidence and holds no current guidance.
[docs/evidence.md](docs/evidence.md) is its index. Open anything under
`docs/benchmarks`, `docs/demos`, `docs/development`, `docs/history` and the
`*-benchmark` folders only to check a specific recorded claim; never edit them.

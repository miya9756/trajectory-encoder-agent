# Decode or compact an archive

Use `trajectory-archive` for a supported complete archive that fits the bounded
in-memory interface. It reconstructs stored trajectories without the original
source arrays. It checks format integrity and preserves the fields supplied by
the decoder; it **does not re-audit original-source position error**.

The installed command and `python -m trajectory_agent.archive_cli` are
equivalent. The commands below use new output names in an existing parent
directory.

## Decode to NumPy arrays

```bash
trajectory-archive decode accepted.trc --output-dir decoded-example
```

For an authored reference archive, provide the matching installed decoder:

```bash
trajectory-archive decode hrtc-example.trc --output-dir decoded-hrtc \
  --decoder hrtc=/absolute/path/to/hrtc_binary_io
```

`--decoder FAMILY=/trusted/path` can be repeated for different families. The
current keys are `mdz`, `hrtc`, `pfpl`, `sperr` and `mixpiece`; each key may appear
once. The adapter validates its saved executable and dependency identities.
The archive cannot select a module or executable path. Native-only archives
need no author binary. Explicit decoder paths may be installed launcher
symlinks; the CLI resolves them to a bounded executable before the adapter's
hash/dependency checks.

Every successful decode writes `X.npy`, `times.npy` and `metadata.json`. Optional
files appear only when the decoded record provides their corresponding field:

| File | Preserved field |
| --- | --- |
| `valid.npy` | Original visibility within the record |
| `track_ids.npy`, `original_track_ids.npy` | Explicit row identities, when present |
| `organ_labels.npy` | Stored organ labels |
| `triangles.npy` | Stored fixed mesh connectivity |
| `retained_tracks.npy`, `source_valid.npy` | Existing coverage-subset information |

The command does not invent IDs, labels, topology or coverage information for a
format that lacks them. For observed-point formats, hidden positions remain
NaN. A mesh record does not acquire a fabricated visibility mask.

`metadata.json` contains `decoded_fields` with each array's shape, dtype,
filename, file length and SHA-256, plus the backend's `decoded_metadata`.
`actual_worker_limits` records the limits installed before numerical imports;
`resource_measurements` records the supervised action's costs. The manifest
explicitly sets `original_source_error_reaudited` to `false`. Historical audit
information inside backend metadata is retained provenance, not a new source
error measurement. A successful source-free decode cannot establish distortion
without the original positions.

## Compact an already accepted archive

```bash
trajectory-archive compact accepted.trc -o compact-example.trc
trajectory-archive decode compact-example.trc --output-dir decoded-compact
```

Compaction adds the lossless `TRCENV01` envelope around one complete checksummed
`TRCODEC1` record. It verifies that unwrapping returns the exact inner bytes,
including their SHA-256, and introduces no further geometry loss. It does not
decode trajectories, choose another numerical codec or audit their source
error. The input should already have passed its encoder's source acceptance.

This operation always creates an envelope. It can increase size; compare the
complete input and output lengths. The JSON summary on stdout includes
`complete_bytes`, `inner_sha256`, `exact_inner_bytes_preserved` and the explicit
absence of a source re-audit. Keep the result as a new artifact rather than
replacing a recorded benchmark witness.

Wrapping an inner selector's winner does not prove it is the smallest
enveloped candidate. Existing uncompressed-byte pruning and codec attribution
remain unchanged. See the [extension guide](extending-codecs.md#optional-lossless-archive-compaction)
for the framing and selection boundary.

## Resource and publication limits

Both subcommands accept these finite limits:

| Option | Default | Allowed range and meaning |
| --- | ---: | --- |
| `--memory-mib` | 768 | 64–768 MiB worker address-space ceiling |
| `--work-mib` | 256 | 1–256 MiB declared workspace, including a 4 MiB I/O reserve |
| `--disk-mib` | 256 | 1–256 MiB output/staging budget |
| `--cpu-seconds` | 90 | 1–90 seconds worker CPU ceiling |
| `--wall-seconds` | 90 | Finite value in `(0,90]`, supervised whole-action wall deadline |

For example:

```bash
trajectory-archive decode accepted.trc --output-dir decoded-bounded \
  --memory-mib 768 --work-mib 256 --disk-mib 128 \
  --cpu-seconds 90 --wall-seconds 90
```

Input files must be nonempty regular files of at most 64 MiB. The supervisor
uses only the standard library; it starts a fresh worker with one CPU affinity,
one numerical thread and process limits applied before numerical imports. A
wall timeout terminates the worker process group. Small but valid requested
budgets may reject a file; the command does not enlarge them automatically.

`--memory-mib` is a process address-space limit, not an aggregate RSS limit.
The parent has a 128 MiB soft address-space cap. At the defaults, parent plus
worker ceilings total 896 MiB; one optional author child inherits at most
another 768 MiB, giving 1,664 MiB concurrent address-space ceilings. Shared
pages and actual resident use differ. The recorded child RSS value is an
individual-process peak, not a sum of concurrent RSS. Parent CPU has its own
ceiling of at most 10 seconds; optional author calls retain their existing
cumulative decoder budget and inherited process limits.

Array writes count output bytes before writing, per-file limits apply, and
staging/log usage is monitored and checked again before publication. This is a
bounded output policy rather than a filesystem quota for every transient
instant. Outputs must be new; their parent directory must already exist.
Archive input/output paths, including their parents, must not be symlinks;
input/output collisions are rejected. Decode publication
uses Linux `renameat2` with no replacement; compact publication uses a new
hard link from same-filesystem staging. Existing files or directories are not
overwritten, including a target that appears before publication. Failed
actions clean their owned staging and publish no partial result. Directory
publication requires Linux `renameat2` support.

## A suffix does not identify the format

The examples use `.trc` as a filename convention. Dispatch uses the actual
magic, schema and whitelisted archive kind. The bounded decoder supports native
packets, native observed fields, fixed-topology mesh/graph archives and the
registered author references/compositions, optionally inside one compact
envelope. The explicit experimental shared-knot field/mesh kinds also use the fixed product-owned decoder whitelist. See the [supported-format table](extending-codecs.md#one-entry-point-for-supported-bounded-archives).

Other formats keep their established routes:

| Input format | Route |
| --- | --- |
| `TRCSTREAM1` native file stream, also commonly named `.trc` | `trajectory-codec decode`, which processes bounded packets |
| `MSEQ0001` indexed `.mseq` sequence | `trajectory-mesh-sequence decode`, or its frame/inspect commands; [sequence guide](mesh-sequences.md) |
| Browser playback bundle | Its [web player/export workflow](../trajectory-player.md) |
| Unknown or unregistered archive kind | Add a validated adapter and explicit dispatch support first |

For an existing native stream, for example:

```bash
trajectory-codec decode stream.trc -o restored.npy \
  --threads 1 --memory-mib 768 --work-mib 256 \
  --cpu-seconds 90 --wall-seconds 90
```

Use a new output prefix. This is the separate existing stream command, with its
own output and deadline semantics; it does not inherit the new archive CLI's
publication policy. Python support for an author archive also does not add that
codec to the browser or make a WebGL player parse it automatically.

[Extension/API guide](extending-codecs.md) · [Shared contracts](../contracts.md) ·
[Usage guide](README.md)

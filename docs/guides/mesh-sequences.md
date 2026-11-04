# Long fixed-topology mesh sequences

The sequence workflow keeps all original vertex rows and frames in independently decodable temporal blocks. A checked index maps an original frame to its payload. Each payload is an existing complete native, MDZ or PFPL mesh archive; the sequence container adds indexing and integrity checks without another geometry quantization step.

## Inputs and compression

Supply a C-order float32/64 NPY shaped `(vertices, frames, 3)`, integer triangles shaped `(faces, 3)` and an optional float64 timestamp vector. Vertex row identities and triangle connectivity must remain fixed. Without a clock file, timestamps are frame indices `0, 1, ...`. Epsilon is an absolute Euclidean error ceiling in the source coordinate units, applied at every original timestamp. It stays constant across blocks.

```bash
python -m trajectory_agent.mesh_sequence compress X.npy \
  --triangles triangles.npy --times times.npy \
  --epsilon 0.005 --codec temporal --block-frames 64 \
  --memory-mib 768 --work-mib 256 \
  --cpu-seconds 600 --wall-seconds 600 \
  -o sequence.mseq
```

The installed `trajectory-mesh-sequence` command is equivalent. Native policies are `temporal`, `delta`, `mesh-graph` and `mesh-balanced`. The optional reference policies are `mdz`, `mdz-joint`, `mdz-selector` and `pfpl`; these require original float32 positions and `--binary /path/to/the/pinned/author/executable`. MDZ selection uses the previously frozen direct/lattice/Morton/joint four-way portfolio. The author numerical methods retain their [attribution and build instructions](../demos/cloth/mdz-hybrids/attribution.md).

The default run directory is `sequence.run/`. Its summary records complete archive bytes, source hashes, sampled-position error, endpoint error, selected block-policy counts and timing. `blocks.jsonl` is a compact decision trace capped at 8 MiB; `trace_complete` says whether all trace rows fit. Outer candidate-row counts are not counts of all nested numerical operations. Diagnostic traces are not needed by the decoder and are outside archive bytes.

The writer freshly decodes and audits every block against the original positions. It hashes input files before and after encoding, checks file identities, and publishes a new archive only after all blocks succeed. The CLI publishes the archive and its summary with rollback on failure; existing files are preserved. Failed attempts retain `failure.json` in their owned run directory. A failed attempt cannot supply a winning partial archive.

## Inspect, seek and decode

```bash
python -m trajectory_agent.mesh_sequence inspect sequence.mseq

python -m trajectory_agent.mesh_sequence frame sequence.mseq \
  --index 120 -o frame.npy

python -m trajectory_agent.mesh_sequence frame sequence.mseq \
  --time 12.35 -o interpolated.npy

python -m trajectory_agent.mesh_sequence decode sequence.mseq \
  --output-limit-mib 1024 -o restored.npy
```

Add `--binary` for reference-codec payloads. A frame command writes positions shaped `(vertices, 3)` plus `.times.npy` and `.triangles.npy` sidecars. Full decoding writes C-order `(vertices, frames, 3)` positions and exact global clock/topology sidecars. Time blocks are scattered into their original row locations; their flattened bytes cannot simply be appended.

Seeking reads the bounded global metadata and the requested payload, rather than the complete archive. A payload checksum is checked when that payload is read. `inspect` verifies metadata/index structure and integrity; it does not claim to have checked unread payloads. Source-free decoding verifies decoded dtype, shape, clocks, topology and coverage. It cannot independently re-audit distortion without the original source positions.

For playback, `--time` linearly interpolates the canonical adjacent decoded frames. A cross-block query keeps one endpoint frame while decoding the neighboring block. Original frames belong to exactly one nonoverlapping interval `[start, stop)`, including a singleton last block. This defines continuous linear playback across block boundaries. The position guarantee concerns original sampled times; it does not certify physical motion or interpolation error between those times.

```python
from functools import partial
from trajectory_codec.mesh_sequence import MeshSequenceReader
from trajectory_agent.mesh_sequence import decode_mesh_block

decoder = partial(decode_mesh_block, binary=None)  # Supply a pinned binary for author payloads.
with MeshSequenceReader("sequence.mseq", max_work_bytes=256 << 20) as sequence:
    frame = sequence.frame(120, decoder)
    positions = sequence.sample(12.35, decoder)
```

## Resource and format limits

The CLI installs one CPU/thread and hard CPU/address-space/wall limits before numerical imports. Defaults are 768 MiB address space per process and 256 MiB numerical workspace. An optional authored subprocess can also have a 768 MiB ceiling, so 768 MiB is not a simultaneous parent-plus-child RAM measurement. Library callers must install equivalent hard process limits.

The format caps a sequence at 8,192 vertices, 16,384 faces and 1,048,576 frames. A block has at most 4,096 frames, 1,048,576 vertex-frame samples and 64 MiB of payload bytes; the index has at most 16,384 entries. Actual codec workspace preflight can reject a smaller request. The global binary clock is at most 8 MiB. Metadata/canonical copies, the current source block, current packet, decoded output and retained seek frames are charged against numerical workspace.

NPY time windows are read separately from every C-order vertex row. The source file is never mapped in its entirety, so its byte size need not fit the process address space. Whole-file input hashes use a fixed 1 MiB buffer. The archive limit defaults to 768 MiB; full decoded output has a separate disk limit. The CLI's wall timer spans the complete action, including hashing, block processing and publication. Library readers and codec callbacks check their own deadlines; library callers must also install hard whole-action limits to cover output writes, synchronization and publication. An expired deadline or exceeded cap is a recorded failure, rather than permission to increase a budget.

The `MSEQ0001` container stores a bounded JSON identity, exact binary clock, compressed lossless topology, a fixed-size index and complete independent mesh payloads. Global metadata/index and each payload have SHA-256 checksums. The index checks contiguous original-frame coverage, ordered nonoverlapping file extents and exact file size. Each complete block also contains its own clock/topology as required by its established decoder; this duplication, the index and every wrapper byte count in final storage. Smaller blocks may improve access latency while increasing archive size.

Capability discovery remains metadata-only:

```bash
python -m trajectory_agent capabilities --scope mesh-sequence
python -m trajectory_agent capabilities --describe mesh-sequence/indexed
```

The original bounded-mesh interfaces and existing archive formats remain available. [Shared acceptance contracts](../contracts.md) · [Fixed-topology meshes](../demos/cloth/README.md).

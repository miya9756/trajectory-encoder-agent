# Documentation

The [compression cookbook](cookbook/report.md) is the single current technical report and usage guide. Read it as [HTML](cookbook/report.html) or [PDF](cookbook/report.pdf).

It covers the data/error contract, codec families, temporal allocation, bounded encoder selection, practical commands, archive decoding, indexed sequences, playback, extension and the evidence-based conclusions.

The [evidence index](evidence.md) links the preserved measurements, source snapshots and validation records. Retired documentation is stored once in a hash-indexed historical snapshot; it is not current usage guidance.

## What is in this folder

| Path | Contents | Read it when |
| --- | --- | --- |
| `cookbook/` | The current report: source `report.md`, built HTML/PDF/TeX and figures | Learning or using the system |
| `evidence.md` | Index of every recorded study | Looking for a measurement |
| `benchmarks/`, `demos/`, `*-benchmark/` | Recorded study results, manifests and measured source snapshots | Checking one specific claim |
| `development/validation/` | Independent review records and their original scripts | Checking how a result was reviewed |
| `history/` | Hash-indexed snapshot of retired documents | Never for current guidance |
| loose `*.json`, `*.csv`, `*.log` here | Earlier validation records listed in the evidence index | Checking one specific claim |

Only `cookbook/report.md` is edited by hand; rebuild its outputs with `python scripts/build_cookbook.py`. Everything else here is preserved evidence and is not edited. The code layout is described in [ARCHITECTURE.md](../ARCHITECTURE.md).

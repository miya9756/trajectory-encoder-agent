# Recorded evidence

This folder holds measurements, not guidance. To use the system, read the [README](../README.md) and the [full reference](../README.agent.md). To understand the method and the results, read the [paper](../paper/trajectory-encoder-agent.pdf), which is the one document for human readers.

| Path | Contents | Read it when |
| --- | --- | --- |
| `evidence.md` | Index of every recorded study | Looking for a measurement |
| `benchmarks/`, `demos/`, `*-benchmark/` | Recorded study results, manifests and measured source snapshots | Checking one specific claim |
| `development/validation/` | Independent review records and their original scripts | Checking how a result was reviewed |
| `history/` | Hash-indexed snapshot of documents retired before the paper | Never for current guidance |
| loose `*.json`, `*.csv`, `*.log` here | Earlier validation records listed in the evidence index | Checking one specific claim |

Nothing here is edited by hand. Some records mention a cookbook: that was the previous human report, removed when the paper replaced it and kept in the git history. The newer measurements behind the paper are in [`paper/data`](../paper/data). The code layout is described in [ARCHITECTURE.md](../ARCHITECTURE.md).

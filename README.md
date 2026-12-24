# Trajectory Encoder Agent

[![Tests](https://github.com/miya9756/trajectory-encoder-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/miya9756/trajectory-encoder-agent/actions/workflows/tests.yml)
[![Home page](https://img.shields.io/badge/home-page-0d6b62.svg)](https://miya9756.github.io/trajectory-encoder-agent/)
[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Paper (PDF)](https://img.shields.io/badge/paper-PDF-b31b1b.svg)](paper/trajectory-encoder-agent.pdf)
[![Gallery on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20gallery-Space-yellow.svg)](https://huggingface.co/spaces/Misong9756/trajectory-encoder-agent-viewer)
[![Archives on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20archives-dataset-yellow.svg)](https://huggingface.co/datasets/Misong9756/trajectory-encoder-agent-archives)

**A compressor for moving points and meshes that keeps a promise on every point.** You give it positions over time and the largest error you accept. It tries a short list of encoders, decodes every result from its bytes, checks every original position against your bound, and keeps the smallest file that passes. Decoding needs only that file.

It also packs scenes of 4D ellipsoids from [4EVER](https://fhahlbohm.github.io/4ever) into files that a player can stream, keeping every geometric value exact unless you allow the centres to move within a bound, and writes dynamic 3D Gaussian scenes as `.tgs` files that the [TEA splat viewer](https://github.com/miya9756/tea-splat-viewer) plays in a browser block by block. The [gallery on Hugging Face](https://huggingface.co/spaces/Misong9756/trajectory-encoder-agent-viewer) plays seven animations and 32 dynamic Gaussian scenes compressed by it, and the [home page](https://miya9756.github.io/trajectory-encoder-agent/) plays five of them beside the results.

![Rate against measured RMS error on the three datasets of the study.](paper/generated/rd_rms.png)

## Try it

Python 3.10 or newer, on Linux, macOS or Windows:

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
```

Make a small example, compress it within 0.005 units, and decode it:

```bash
python scripts/make_example.py --output-dir example-data

trajectory compress example-data/tracks.npy \
  --times example-data/times.npy --valid example-data/valid.npy \
  --epsilon 0.005 --profile balanced \
  -o example.trc --output-dir runs/compress

trajectory decode example.trc -o restored.npy
```

`example.trc` is the result. `runs/compress/report.html` shows every candidate that was tried and why the winner won. To look at an archive in your browser (served on your own machine only):

```bash
trajectory player serve --archive-dir archives
```

The seven archives in [archives/](archives/README.md) are stored with Git LFS (`git lfs pull` fetches them); they are also [on Hugging Face](https://huggingface.co/datasets/Misong9756/trajectory-encoder-agent-archives).

Meshes, fields with births, long sequences, 4EVER scenes and dynamic Gaussian scenes have their own commands; [README.agent.md](README.agent.md) lists them all. From Python, one call covers every kind:

```python
from trajectory_agent import compress, decode

result = compress(X, epsilon=0.005)   # add triangles=, track_ids=, ... for the other kinds
record = decode(result.data)
```

## What you can rely on

- Every original position comes back within your bound. This is checked, not estimated.
- The size counts everything the decoder needs.
- A candidate that crashes, times out or stops halfway can never win.
- The default needs no other program, no GPU and no network. Every machine decodes a file to the same numbers; the encoder fits its models in floating point, so machines with different linear-algebra libraries (MKL, OpenBLAS) can write slightly different files, each checked against your bound.

## Results

At a tolerance of 0.05% of the object size, in bits per point per frame (raw floats cost 96). The right column is MDZ with the same bases; the paper has every other encoder.

| Data | This system | Best list built on published encoders |
| --- | ---: | ---: |
| Growing plant, 1 point field | 1.29 | 2.73 |
| Cloth, 6 simulated garments | 3.40 | 4.99 |
| DeformingThings4D, 6 animated characters | 1.87 | 2.90 |
| 16 characters it was not designed on | 2.24 | 3.43 |
| 5 captured Gaussian scenes | 2.29 | 3.64 |

The 17 scenes of the 4EVER release take 349.2 MB instead of 1,260.8 MB (3.61 times smaller), with every geometric value exact and the colour detail taken from a shared palette.

## Read more

- **[The paper (PDF)](paper/trajectory-encoder-agent.pdf)**: the method, the formats and every measurement.
- **[README.agent.md](README.agent.md)**: the full reference: every command, option and guarantee, and all results. Written for AI agents, useful for anyone.
- [ARCHITECTURE.md](ARCHITECTURE.md): where everything is in the code. [AGENTS.md](AGENTS.md): the rules for changing it.
- [ROADMAP.md](ROADMAP.md): how the work went, what was tried and dropped, and what is next.
- [Third-party data](LICENSES/DATA-NOTICE.md): what data the repository holds and whom to credit.

## Contributors

Mingyang Song designed the project, directs it and maintains it. Claude (Anthropic), working through Claude Code, contributed code, experiments and documents under that direction; the commits it helped write name it as co-author.

## Licence

The code is under the [Apache License 2.0](LICENSE), copyright 2026 Mingyang Song. The PLAS port keeps its author's notice ([PLAS-NOTICE.md](LICENSES/PLAS-NOTICE.md)), and the reference drivers under `benchmarks/reference_drivers/` keep the terms of the encoders they adapt: the HRTC driver is GPL-3.0-or-later ([NOTICE.txt](benchmarks/reference_drivers/NOTICE.txt)). The seven archives are compressed third-party data, passed on under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with the credits in [archives/README.md](archives/README.md).

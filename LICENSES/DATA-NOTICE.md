# Third-party data: what this repository contains and whom to credit

This file states which third-party data the repository contains, under which terms, and which sources it only measures. The bibliography of the report (`paper/refs.bib`) gives the full references.

## Data contained in the repository

Seven compressed archives under `archives/`: six cloth meshes of the ClothTransformer dataset and the GrowFields field. Both derive from data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and are passed on under it; `archives/README.md` gives the credits and states what was changed (lossy compression within a stated tolerance). The same seven files are published as a [Hugging Face dataset](https://huggingface.co/datasets/Misong9756/trajectory-encoder-agent-archives) under the same licence and credits.

Nothing else in the repository is third-party geometry. `trajectory_agent/web/player/demo.tview`, the fixtures under `tests/fixtures` and the scenes written by `scripts/make_primitive_example.py` are synthetic. The records under `docs/` and `paper/data` hold sizes, times, hashes, logs and plans of the measurements, not the measured geometry.

## Data that is measured but not contained

| Source | Use here | Reference | Terms as stated by the source |
| --- | --- | --- | --- |
| ClothTransformer dataset | six cloth meshes of the study | Zhang et al., NeurIPS 2026 (arXiv:2605.27852); https://huggingface.co/datasets/YuCrazing/ClothTransformer-dataset | CC BY 4.0 |
| GrowFields field | one point field of the study, integrated from a reduced GrowFields model trained locally (`scripts/train_growfields_demo.py`); not measured data | Gajardo et al., ECCV 2026 (code: MIT); training scans from Gajardo Castillo et al., *Leaf-Tip Keypoint Annotations and Temporally Aligned Point Cloud Sequences of TrackPlant3D*, ETH Zurich, 2026, doi:10.3929/ethz-c-000806887, which asks that TrackPlant3D (Li et al., 2024) and Pheno4D (Schunck et al., 2021) be cited as well | CC BY 4.0 for the dataset |
| DeformingThings4D | characters and animals of the study and of the tests | Li et al., ICCV 2021 | DeformingThings4D Terms of Use (granted on request; non-commercial research). No part of the dataset is redistributed here. |
| Dynamic 3D Gaussians | foreground centres of six scenes | Luiten et al., 3DV 2024; captured in the CMU Panoptic Studio (Joo et al., ICCV 2015) | no licence stated for the released data |
| Sumner and Popović meshes | five classic animations | Sumner and Popović, ACM TOG 2004 | no licence stated; an acknowledgement is requested |
| MIT articulated mesh animation | ten captured sequences | Vlasic et al., ACM TOG 2008 | no licence stated |
| Water-3D | four fluid trajectories | Sanchez-Gonzalez et al., ICML 2020 | no licence stated on the dataset page |
| 4EVER scenes | 17 scenes of dynamic 4D ellipsoids, compressed in the `primitives` scope (`docs/benchmarks/4ever-scenes`) | Hahlbohm et al., arXiv:2611.37956, 2026; https://huggingface.co/datasets/fhahlbohm/4ever | no licence stated on the dataset card; the 4EVER code and viewer are Apache-2.0 |

The mesh data used in this project was made available by Robert Sumner and Jovan Popović from the Computer Graphics Group at MIT.

## Encoders by other authors

MDZ, HRTC, SPERR, PFPL and Mix-Piece are run as programs built from their authors' sources; none of them is included. The PLAS sorter has its own notice (`PLAS-NOTICE.md`). FFmpeg and x265 are used through an installed FFmpeg.

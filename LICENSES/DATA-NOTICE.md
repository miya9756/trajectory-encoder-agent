# Third-party data: what this repository contains and whom to credit

This file states which third-party data the repository contains, under which terms, and which sources it only measures. The bibliography of the report (`paper/refs.bib`) gives the full references.

## Data contained in the repository

**GrowFields demo bundles** (`trajectory_agent/web/growfields/growth.btrj`, `reference.btrj`, with `provenance.json` and `report.json`).

- What they are: 2,981 point trajectories over 97 sample times, with organ labels. They were integrated from a reduced GrowFields model that this project trained for the demo on the sequence `maize_control_plant2`. They are not measured tracks, not an author checkpoint and not a reproduction of the GrowFields paper.
- Source data: J. Gajardo Castillo, S. Prokudin, L. Roth, S. Tang and M. Volpi, *Leaf-Tip Keypoint Annotations and Temporally Aligned Point Cloud Sequences of TrackPlant3D*, ETH Zurich, 2026, doi:10.3929/ethz-c-000806887. Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). That release asks that its sources be cited as well: TrackPlant3D (D. Li, L. Liu, S. Xu and S. Jin, *Computers and Electronics in Agriculture* 226, 2024, doi:10.1016/j.compag.2024.109435) and, for the maize scans, Pheno4D (D. Schunck et al., *PLOS ONE* 16(8), 2021, doi:10.1371/journal.pone.0256340).
- Model: J. Gajardo, M. Volpi, M. Mihajlovic, S. Tang, L. Roth and S. Prokudin, *GrowFields: Compositional 4D Neural Fields for Topology-Changing Plant Growth*, ECCV 2026, doi:10.1007/978-3-032-37393-9_22. Its code (MIT licence, https://github.com/Joaquin-Gajardo/growfields) was used to train the model and is not included here.
- Changes made: a reduced model was trained on the scans of one sequence; trajectories were integrated from it; they were compressed with this project's encoders (`growth.btrj`) and stored uncompressed for comparison (`reference.btrj`).
- The bundles are redistributed under CC BY 4.0 with this attribution.

Nothing else in the repository is third-party geometry. `trajectory_agent/web/player/demo.tview` and the fixtures under `tests/fixtures` are synthetic. The records under `docs/` and `paper/data` hold sizes, times, hashes, logs and plans of the measurements, not the measured geometry.

## Data that is measured but not contained

| Source | Use here | Reference | Terms as stated by the source |
| --- | --- | --- | --- |
| ClothTransformer dataset | six cloth meshes of the study | Zhang et al., NeurIPS 2026 (arXiv:2605.27852); https://huggingface.co/datasets/YuCrazing/ClothTransformer-dataset | CC BY 4.0 |
| DeformingThings4D | characters and animals of the study and of the tests | Li et al., ICCV 2021 | DeformingThings4D Terms of Use (granted on request; non-commercial research). No part of the dataset is redistributed here. |
| Dynamic 3D Gaussians | foreground centres of six scenes | Luiten et al., 3DV 2024; captured in the CMU Panoptic Studio (Joo et al., ICCV 2015) | no licence stated for the released data |
| Sumner and Popović meshes | five classic animations | Sumner and Popović, ACM TOG 2004 | no licence stated; an acknowledgement is requested |
| MIT articulated mesh animation | ten captured sequences | Vlasic et al., ACM TOG 2008 | no licence stated |
| Water-3D | four fluid trajectories | Sanchez-Gonzalez et al., ICML 2020 | no licence stated on the dataset page |

The mesh data used in this project was made available by Robert Sumner and Jovan Popović from the Computer Graphics Group at MIT.

## Encoders by other authors

MDZ, HRTC, SPERR, PFPL and Mix-Piece are run as programs built from their authors' sources; none of them is included. The PLAS sorter has its own notice (`PLAS-NOTICE.md`). FFmpeg and x265 are used through an installed FFmpeg.

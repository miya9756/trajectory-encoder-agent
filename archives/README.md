# Archives

Seven archives written by the default selectors at the tightest tolerance of the study (`0.0001 ×` the diagonal of the first frame's bounding box for a mesh, 0.125 source units for the point field). They are here so that the viewer and the decoder have real files to open. Only fields whose source licence allows passing them on are included.

| File | Field | Tracks × frames | Size | Bits per position | Path chosen |
| --- | --- | ---: | ---: | ---: | --- |
| `cloth-garment-23.trc` | garment 23 | 3,111 × 240 | 850,683 B | 9.11 | `basis+sparse` |
| `cloth-garment-22.trc` | garment 22 | 3,616 × 240 | 515,313 B | 4.75 | `basis+sparse` |
| `cloth-grasp-437.trc` | grasp 437 | 4,000 × 240 | 1,650,006 B | 13.75 | `basis+sparse` |
| `cloth-grasp-855.trc` | grasp 855 | 4,000 × 240 | 626,749 B | 5.22 | `basis+sparse` |
| `cloth-collision-759.trc` | collision 759 | 3,600 × 240 | 258,791 B | 2.40 | `basis+sparse` |
| `cloth-collision-204.trc` | collision 204 | 3,600 × 240 | 635,714 B | 5.89 | `basis+sparse` |
| `growfields-bake.trc` | GrowFields field, with births and organ labels | 2,981 × 97 | 63,145 B | 2.14 | `morton+basis+sparse` |

Raw float32 positions cost 96 bits each. `manifest.json` gives, for every file, the tolerance, the measured worst error against the source, and the SHA-256. Each archive was decoded from these bytes and compared with its source before it was added, and none exceeds its tolerance.

## Opening them

```bash
trajectory player serve --archive-dir archives
```

```bash
trajectory decode archives/cloth-garment-23.trc --output-dir garment-23
```

The second command writes the positions, times and triangles as `.npy` files into a new folder.

## Getting the files

The same files, with `manifest.json` and these credits, are [on Hugging Face](https://huggingface.co/datasets/Misong9756/trajectory-encoder-agent-archives). In the repository the `.trc` files are stored with Git LFS. After `git clone`, run `git lfs pull` once if your Git does not fetch them by itself. A ZIP downloaded from the repository page holds small pointer files instead of the archives, unless the repository's setting "Include Git LFS objects in archives" is switched on; the viewer says so when it meets one.

## Credits and licence

These files are compressed versions of third-party data and are passed on under the terms of that data, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The compression is lossy within the stated tolerance; nothing else was changed.

- **Cloth.** Six simulations of the ClothTransformer dataset (`sims_garment_anim_all/sim_00023` and `sim_00022`, `sims_grasp_all_case1/sim_00437` and `sim_00855`, `sims_collision_all_static_1k/sim_00759` and `sim_00204`; cloth vertices and triangles only, without the colliders): Y. Zhang, Y. Shao, W. Ouyang, Y. Lan, Z. Liang, C. Wu, X. Xu and X. Pan, *ClothTransformer: Unified Latent-Space Transformers for Scalable Cloth Simulation*, NeurIPS 2026, arXiv:2605.27852; dataset at https://huggingface.co/datasets/YuCrazing/ClothTransformer-dataset, revision 46fed64c, CC BY 4.0. The dataset card names the assets it builds on: the garments of the grasp simulations come from the *Dataset of 3D Garments with Sewing Patterns* (CC BY 4.0, doi:10.5281/zenodo.5267549).
- **GrowFields field.** 2,981 trajectories integrated from a reduced GrowFields model that this project trained on one sequence (`maize_control_plant2`). It is not measured data and not an author checkpoint. Model: J. Gajardo, M. Volpi, M. Mihajlovic, S. Tang, L. Roth and S. Prokudin, *GrowFields: Compositional 4D Neural Fields for Topology-Changing Plant Growth*, ECCV 2026, doi:10.1007/978-3-032-37393-9_22. Training scans: J. Gajardo Castillo, S. Prokudin, L. Roth, S. Tang and M. Volpi, *Leaf-Tip Keypoint Annotations and Temporally Aligned Point Cloud Sequences of TrackPlant3D*, ETH Zurich, 2026, doi:10.3929/ethz-c-000806887, CC BY 4.0, which asks that TrackPlant3D (D. Li, L. Liu, S. Xu and S. Jin, 2024, doi:10.1016/j.compag.2024.109435) and Pheno4D (D. Schunck et al., 2021, doi:10.1371/journal.pone.0256340) be cited as well.

The archives of the other sources of the report (DeformingThings4D, Dynamic 3D Gaussians, the Sumner and Popović meshes, the captured sequences, Water-3D) are not included: their terms do not allow it or state no licence. The report's reproduction commands regenerate them from your own copy of the data.

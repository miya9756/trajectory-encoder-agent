# PLAS attribution and execution policies

`trajectory_codec/plas_grid.py` is a NumPy/SciPy CPU adaptation of Parallel
Linear Assignment Sorting (PLAS), Copyright 2024 Wieland Morgenstern, licensed
under Apache License 2.0. The original license is reproduced in
`PLAS-Apache-2.0.txt`.

Upstream: https://github.com/fraunhoferhhi/PLAS

Pinned commit: `4f1109c94f29a5a6de62bdf8f20cb3ce1ff0e680`

Reference source: `plas/core.py`, SHA-256
`dc9329fe30a09b3caf1b244ab51a87f225b696a46bdbdbc2c675aa111a21fc95`.

Paper: Wieland Morgenstern et al., *Compact 3D Scene Representation via
Self-Organizing Gaussian Grids*, https://arxiv.org/abs/2312.13299.

The adaptation retains multiscale Gaussian targets, randomly shifted spatial
blocks, randomized four-element assignment groups and exhaustive 24-permutation
assignment. It replaces PyTorch/Kornia with float64 NumPy/SciPy CPU operations,
uses an explicit target-to-source permutation convention, normalizes descriptors
by a common scale/translation, fixes the random seed, caps convergence at four
shifted configurations and twelve assignment passes per radius, preserves
padding as explicit grid slots, and retains the best completed neighbor-energy
witness including the input order. These implementation and resource policies
are recorded in codec metadata. It does not claim bitwise equivalence to the
upstream implementation or reproduce upstream GPU timings.

`trajectory_codec/plas_cuda.py` and its owned `_plas_cuda_worker.py` are an
optional adapter to the **unmodified**, separately installed upstream PLAS CUDA
implementation. Before importing that package, the worker verifies its
`plas/core.py` against the SHA-256 above. It uses common scalar normalization,
float32 input, mean-descriptor padding and a fixed initial shuffle/seed. The
actual sorted padded grid is preserved; no real trajectory is dropped. The
upstream convergence loops are unchanged and run within an external wall/CPU
deadline. The helper has one CPU and an explicitly declared 8 GiB hard address
space cap, separate from the parent's bounded auxiliary workspace. Its PyTorch
caching allocator is limited to at most 512 MiB; CUDA context/driver memory and
non-PyTorch allocations are outside that allocator cap and are not claimed to
have a whole-device hard cap. Peak allocated/reserved bytes and actual child
limits are returned in diagnostics. Dependency or CUDA failure is explicit;
there is no silent CPU fallback. Hardware and software provenance accompany
any measured run; upstream GPU performance is not inferred from CPU results.

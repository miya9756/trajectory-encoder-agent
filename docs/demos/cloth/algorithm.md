# Two additional codec choices for fixed-topology meshes

The cloth study tests two new representations: a shared coarse-control motion predictor and a topology-aware integer prediction reference. Both retain every vertex and original timestamp. Static triangle connectivity is lossless and counted in each complete archive.

![Shared control motion, topology-aware prediction and the corresponding-surface position bound.](figures/mesh-methods.svg)

The figure is schematic. It illustrates representations and guarantees, not a measured fit or compression result. Rebuild its PNG/SVG assets from the project root with:

```bash
python scripts/build_mesh_method_figure.py --output-dir docs/demos/cloth/figures
```

## Shared coarse-control motion: `control-field`

Consider one local tile of at most 256 vertex trajectories, normally 128. Let `s_i` be vertex `i`'s serialized-and-decoded first-visible seed. Its bounding box defines a small tensor-product lattice. Exactly constant seed axes are omitted: an axis-aligned planar tile needs four controls, a line two, and coincident seeds one. The maximum is eight controls in 3D. No fitted threshold is used to identify a constant axis.

For normalized seed coordinates `u_ia` in `[0,1]`, corner `c` has static weight

$$
W_{ic}=\prod_{a\in\text{active axes}}u_{ia}^{b_{ca}}(1-u_{ia})^{1-b_{ca}},
$$

where `b_ca` is that corner's zero/one bit. These weights are nonnegative and sum to one. The decoder reconstructs them from decoded seeds and canonical saved bounds; the archive does not store a full weight matrix.

At each original time, visibility-weighted least squares fits virtual control displacement curves to the tile. The controls are virtual spatial coefficients, not necessarily actual mesh vertices. Their curves use the existing time-aware polynomial codec. With `tau_i` the vertex's first visible sample, the saved model predicts

$$
P_i(t)=s_i+\sum_cW_{ic}\bigl(\widehat C_c(t)-\widehat C_c(\tau_i)\bigr).
$$

For a fully visible fixed-topology mesh, every `tau_i` is the first frame time `t_0`.

The encoder first serializes and decodes this model, then forms `R = X-P`. Existing correction codecs encode the remaining motion. The final result is `cast_source(P + decoded_R)` and must pass a fresh maximum Euclidean position audit. A seed-only predictor competes against the lattice, and raw original values remain a safe correction fallback. The inner choice uses a compressed local-component proxy; outer agent comparisons count complete packets and archives.

This model extends affine seed features with coordinate products, allowing bilinear or trilinear spatial deformation. Unlike representative anchors, its virtual controls are jointly fitted. Unlike an SVD basis, it fixes a spatial lattice basis. It requires no learned network and does not inspect triangle edges.

This is a bounded coarse-control prototype, **not a reproduction of the 2026 mean-value-coordinate cage-compression paper**. It constructs no watertight cage and performs no mesh simplification. Its default tile search has two model directions: seed-only and lattice. Control curves, seeds, normalization, corrections, order and headers all contribute to bytes. Model-fitting tolerances alone are not final geometry certificates.

## Topology-aware reference: `mesh-graph`

This reference uses the actual triangle edges. A deterministic breadth-first forest visits every original vertex, including isolated vertices and disconnected components. The complete packet stores the forest and vertex permutation alongside exact faces and float64 timestamps.

Coordinates are first quantized with a saved origin `o` and grid spacing `q`, nominally `1.9 * epsilon / sqrt(3)`:

$$
Q_i(t)=\operatorname{round}((X_i(t)-o)/q),\qquad
G_i(t)=Q_i(t)-Q_{\operatorname{parent}(i)}(t).
$$

A component root stores its own quantized coordinates instead of a parent difference. The codec then applies first or second temporal differences to `G` and Zstd-compresses the numerical records. Integer prefix sums and parent addition reverse these transforms exactly; differences introduce no additional geometric loss. Actual decoded quantization is audited after casting to the source dtype. Unsafe numerical ranges or tiny tolerances can retain an exact raw-Zstd witness.

The encoder compares complete raw and graph packets, including all topology, tree, ordering, timing and quantization metadata. This is a small deterministic reference implementation, **not a published codec or a claim of state of the art**.

Its context differs from the native trajectory policies: those use independent 128-track packets in this study; the graph reference uses one bounded whole-mesh packet. Its graph-specific caps are 8,192 vertices, 4,096 frames, 1,048,576 vertex–time slots and 131,072 faces, subject to the workspace guard. The full-mesh selection frontend has a stricter 16,384-face cap. Whole-field topology context is part of the comparison and must remain visible when interpreting results.

## What the vertex error bound implies for a surface

At an original frame, take identical triangle connectivity and retain every vertex. Any corresponding point on a triangle has nonnegative barycentric weights whose sum is one. If every vertex error is at most epsilon, then

$$
\left\|\sum_{j=1}^{3}\lambda_j(v_j-\widehat v_j)\right\|_2
\leq\sum_{j=1}^{3}\lambda_j\|v_j-\widehat v_j\|_2
\leq\epsilon.
$$

Thus the same-barycentric surface-position error is also at most epsilon at the audited frames. This is not a bound on normal angles, triangle orientation, derivatives, collision preservation or the unknown physical motion between frames. The mesh audit separately reports normal-angle, flip and degeneracy measurements; it does not certify absence of self-intersections.

## Which agent chooses these representations?

The new bounded mesh frontend compares **complete small meshes**. Its profiles contain three, seven or eleven configured policies. It freshly decodes and audits each complete result and chooses the smallest passing archive. Resource failures and times remain evidence. This workflow is distinct from the generic trajectory agent's bounded **pilot** selection followed by streaming full-field audits.

All mesh policies preserve full connectivity and vertex coverage; arbitrary vertex dropping would invalidate incident triangles. Neither a schematic shared-motion model nor a low predictive residual establishes a compression gain: the measured complete archive and final decoded audit decide.

[Cloth study and usage](README.md) · [Illustrated codec guide](../../codec-guide/README.md) · [Source implementation](../../../trajectory_codec/control_field.py) · [Graph reference source](../../../trajectory_codec/mesh_graph.py)

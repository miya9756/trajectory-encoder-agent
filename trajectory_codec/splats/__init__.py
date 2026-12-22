"""Gaussian-splat sequences as a ``.tgs`` file: a reference stored once, then time blocks.

A trained dynamic 3D Gaussian scene is a fixed set of Gaussians whose centres
and rotations move. ``container`` is the indexed file, laid out for HTTP range
requests; ``ply`` reads the canonical attributes of a 3DGS point cloud;
``reference`` codes what does not move (appearance, and the whole state of the
Gaussians that stay within half the bound); ``rows`` decides which rows move and
their stored order; ``tiles`` checks that a TEA tile archive is in the subset a
viewer decodes; ``archive`` decodes a file and ``audit`` compares it with its
source.

Selection and encoding of the moving fields live in ``trajectory_agent.splats``.
No numerical package is imported at module level.
"""

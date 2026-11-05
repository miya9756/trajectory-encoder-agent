# Validation evidence

`review.json` combines the completed numerical study, independent metadata audit and distinct regression outcomes. Initial import-path diagnostics and the three configured-thread failures are preserved; `thread-tests.json` records their successful rerun with the required Numba maximum and one-CPU affinity. No scientific case was retried.

The Python files here are the exact launch/review scripts used in the external working directory. Their relative `product`, `primary` and cache paths describe that original layout; they are provenance, not installed entry points. For a portable metadata-only report rebuild use `scripts/build_knot_comparison_report.py` and the study guide. Original trajectories, author builds and accepted packet witnesses remain external.

All five pages of the final PDF were rendered with system Poppler and visually reviewed. The bundled Poppler requires a newer host glibc; the system renderer succeeded. This affects presentation tooling only.

"""Experimental bounded-mesh portfolio: native witness, MDZ and domain hybrids.

Optional external MDZ author binary required. Library callers install hard
process/CPU limits, as for the other reference adapters. All methods retain
every original vertex and timestamp. See docs/demos/cloth/mdz-hybrids/attribution.md.
"""
from __future__ import annotations
import importlib
import math
from benchmarks import mdz_reference as mdz


def _kind(blob):
    from trajectory_codec import container
    metadata = container.packet_info(blob)["metadata"]
    if not isinstance(metadata, dict) or not isinstance(metadata.get("kind"), str):
        raise ValueError("Archive metadata must identify a string decoder kind")
    return metadata["kind"]


def decode_archive(blob, *, binary, max_work_bytes=256 << 20, wall_seconds=88):
    """Dispatch using the mode already inside a complete self-contained packet."""
    from trajectory_codec import mesh_archive
    kind = _kind(blob)
    modules = {"mdz-mesh-reference": "benchmarks.mdz_reference",
               "mdz-ordered-mesh-reference": "benchmarks.mdz_ordered",
               "mdz-shared-model-reference": "benchmarks.mdz_models",
               "mdz-ordered-shared-model-reference": "benchmarks.mdz_ordered_models"}
    if kind in modules:
        return importlib.import_module(modules[kind]).decode_archive(blob, binary=binary,
            max_work_bytes=max_work_bytes, wall_seconds=wall_seconds)
    return mesh_archive.unpack_mesh(blob, max_work_bytes=max_work_bytes, threads=1)


def _audit(X, clock, faces, epsilon, blob, binary, budget, work):
    import numpy as np
    from trajectory_codec import api, mesh_metrics
    decoded = decode_archive(blob, binary=binary, max_work_bytes=work, wall_seconds=budget.remaining()[0])
    if (decoded.positions.shape != X.shape or decoded.positions.dtype != X.dtype
            or not np.array_equal(decoded.times, clock) or not np.array_equal(decoded.triangles, faces)):
        raise ValueError("Portfolio witness changed original mesh identities")
    result = api.audit(X, decoded.positions, np.ones(X.shape[:2], bool), epsilon)
    if not result["passed"]: raise ValueError("Portfolio witness failed source-dtype XYZ audit")
    normals = mesh_metrics.compare_mesh(X, decoded.positions, faces, times=clock, max_work_bytes=work)
    return dict(complete_bytes=len(blob), audit_passed=True, full_coverage=True,
        source_shape=list(X.shape), source_dtype=X.dtype.str, visible_samples=int(X.shape[0]*X.shape[1]),
        raw_geometry_bytes=int(X.nbytes+clock.nbytes+faces.nbytes), epsilon=float(epsilon),
        max_error=result["max_error"], rms_error=result["rms_error"], **{k:v for k,v in normals.items() if k.startswith("normal_")})


def encode_candidate(X, times, triangles, epsilon, *, binary, model_profile=None, ordering_profile=None, combined_profile=None,
                     native_witness=None, model_storage='auto-bitplanes', max_work_bytes=256 << 20, wall_seconds=88):
    """Return the smallest passing complete archive and a finite decision record.

    Direct MDZ always competes. Optional model/ordering profiles should be frozen
    on calibration data. A previously produced native archive may compete after
    a fresh full source audit. No extra portfolio wrapper is needed: each mode
    is identified in its existing header. Failures remain in the decision.
    """
    if model_storage not in ('legacy','auto-bitplanes'):raise ValueError('Unknown lossless shared-model storage policy')
    budget = mdz._Budget(wall_seconds); work = mdz._work(max_work_bytes)
    clock, faces, _ = mdz._inputs(X, times, triangles, epsilon, work)
    binary, digest = mdz._binary(binary)
    policies = [("MDZ", "benchmarks.mdz_reference", "adp-full")]
    for label, module, profile in (("model", "benchmarks.mdz_models", model_profile),
                                    ("ordering", "benchmarks.mdz_ordered", ordering_profile),
                                    ("combined", "benchmarks.mdz_ordered_models", combined_profile)):
        if profile is not None:
            if profile not in importlib.import_module(module).PROFILES: raise ValueError("Unknown frozen hybrid profile")
            policies.append((label, module, profile))
    best = None; rows = []
    if native_witness is not None:
        try:
            if not isinstance(native_witness, bytes) or len(native_witness) > 38 << 20: raise ValueError("Expected a bounded native witness")
            if _kind(native_witness) not in ("fixed-topology-mesh", "fixed-topology-mesh-graph"):
                raise ValueError("Native witness must use a native mesh mode")
            metrics = _audit(X, clock, faces, epsilon, native_witness, binary, budget, work)
            rows.append(dict(label="native-witness", status="pass", complete_bytes=len(native_witness), metrics=metrics))
            best = (native_witness, metrics, "native-witness")
        except (ValueError, MemoryError, RuntimeError) as error:
            rows.append(dict(label="native-witness", status="failed", complete_bytes=None, error=str(error)))
    for label, module, profile in policies:
        wall, cpu = budget.remaining()
        try:
            model_options={'model_storage':model_storage} if label in ('model','combined') else {}
            blob, metrics = importlib.import_module(module).encode_candidate(X, clock, faces, epsilon,
                binary=binary, profile=profile, max_work_bytes=work, wall_seconds=min(wall, cpu), **model_options)
            if (not isinstance(blob, bytes) or not 0 < len(blob) <= 42 << 20
                    or not metrics.get("audit_passed") or not metrics.get("full_coverage")
                    or not math.isfinite(metrics["max_error"]) or metrics["max_error"] > epsilon
                    or metrics["complete_bytes"] != len(blob)):
                raise ValueError("Reference failed complete-packet contract")
            rows.append(dict(label=label, profile=profile, status="pass", complete_bytes=len(blob), metrics=metrics))
            if best is None or len(blob) < len(best[0]): best = (blob, metrics, label)
        except (ValueError, MemoryError, RuntimeError) as error:
            rows.append(dict(label=label, profile=profile, status="failed", complete_bytes=None, error=str(error)))
        budget.remaining()
    if best is None: raise ValueError("No portfolio member passed the complete source audit: " + str(rows))
    if mdz._binary(binary)[1] != digest: raise ValueError("MDZ binary changed during selection")
    blob, metrics, label = best
    return blob, dict(metrics, selected_label=label, candidates=rows,
        selection_rule="Smallest complete passing archive; byte ties retain earlier candidate",
        external_decoder_required=label != "native-witness", portfolio_wrapper_bytes=0, model_storage=model_storage)

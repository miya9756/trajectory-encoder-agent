"""Experimental bounded-mesh portfolio: native witness, MDZ and domain hybrids.

Optional external MDZ author binary required. Library callers install hard
process/CPU limits, as for the other reference adapters. All methods retain
every original vertex and timestamp. See docs/demos/cloth/mdz-hybrids/attribution.md.
"""

from __future__ import annotations
import importlib
import math
import time
from trajectory_codec.author import reference_mdz as mdz
from trajectory_common.archive_registry import decoder_route


def _metadata(blob):
    from trajectory_codec import container

    metadata = container.packet_info(blob)['metadata']
    if not isinstance(metadata, dict) or not isinstance(metadata.get('kind'), str):
        raise ValueError('Archive metadata must identify a string decoder kind')
    return metadata


def decode_archive(blob, *, binary, max_work_bytes=256 << 20, wall_seconds=88):
    """Dispatch only native witnesses and the four complete MDZ mesh modes."""
    from trajectory_codec.mesh import mesh_archive, mesh_topology_envelope

    metadata = _metadata(blob)
    route = decoder_route(metadata, scope='mdz-portfolio')
    if metadata['kind'] == mesh_topology_envelope.KIND:
        return mesh_topology_envelope.decode_archive(
            blob,
            binary=binary,
            max_work_bytes=max_work_bytes,
            wall_seconds=wall_seconds,
            allowed_inner_kinds=(
                'fixed-topology-mesh',
                'fixed-topology-mesh-graph',
                'mdz-mesh-reference',
                'mdz-ordered-mesh-reference',
                'mdz-shared-model-reference',
                'mdz-ordered-shared-model-reference',
            ),
        )
    if route.family is not None:
        return getattr(importlib.import_module(route.module), route.entrypoint)(
            blob, binary=binary, max_work_bytes=max_work_bytes, wall_seconds=wall_seconds
        )
    return mesh_archive.unpack_mesh(blob, max_work_bytes=max_work_bytes, threads=1)


def _audit(
    X, clock, faces, epsilon, blob, binary, budget, work, *, normal_diagnostics=True, context=None
):
    from trajectory_common.reference_encoding import EncodingWork
    from trajectory_codec.mesh import mesh_identity

    context = context or EncodingWork((0, 0, 0), 0, work)
    wall, cpu = budget.remaining()
    start = time.monotonic()
    record = decode_archive(blob, binary=binary, max_work_bytes=work, wall_seconds=min(wall, cpu))
    decoded = time.monotonic() - start
    start = time.monotonic()
    metrics = mesh_identity.audit_record(
        X,
        clock,
        faces,
        epsilon,
        record,
        max_work_bytes=work,
        normal_diagnostics=normal_diagnostics,
        audit_counter=context.increment,
    )
    metrics.update(
        complete_bytes=len(blob),
        source_shape=list(X.shape),
        source_dtype=X.dtype.str,
        visible_samples=int(X.shape[0] * X.shape[1]),
        raw_geometry_bytes=int(X.nbytes + clock.nbytes + faces.nbytes),
        raw_topology_bytes=int(faces.nbytes),
        decode_seconds=decoded,
        audit_seconds=time.monotonic() - start,
    )
    budget.remaining()
    return metrics


def encode_candidate(
    X,
    times,
    triangles,
    epsilon,
    *,
    binary,
    model_profile=None,
    ordering_profile=None,
    combined_profile=None,
    basis_profile=None,
    rig_profile=None,
    native_witness=None,
    model_storage='auto-bitplanes',
    topology_storage='legacy',
    max_work_bytes=256 << 20,
    wall_seconds=88,
    normal_diagnostics=True,
    reuse_work=True,
    prune_dominated=True,
):
    """Return the smallest passing complete archive and a finite decision record.

    Direct MDZ always competes. Optional model/ordering profiles should be frozen
    on calibration data. ``basis_profile`` adds an integer linear base with an
    MDZ residual as one more member, and ``rig_profile`` a fitted integer rig
    (alone or under that linear base) with an MDZ residual as another; both are
    off by default, so existing callers measure exactly the members they
    measured before. ``topology_storage='compact'`` lets every member store the
    triangle list in the smallest of three exact, order-preserving packets
    (``mesh/topology_packet.py``); the default keeps the bytes of earlier runs.
    A previously produced native archive may compete after
    a fresh full source audit. No extra portfolio wrapper is needed: each mode
    is identified in its existing header. Failures remain in the decision.
    Caller-owned source arrays and an optional caller-owned native witness are
    excluded from workspace; internally retained packets and caches are charged.
    With exact byte pruning, a private payload that cannot beat an already
    source-audited incumbent is discarded without being accepted or decoded.
    All potential winners still require fresh complete source acceptance.
    """
    from trajectory_common.reference_encoding import EncodingWork, DominatedPayload, boolean

    boolean(normal_diagnostics, 'normal_diagnostics')
    boolean(reuse_work, 'reuse_work')
    boolean(prune_dominated, 'prune_dominated')
    if model_storage not in ('legacy', 'auto-bitplanes'):
        raise ValueError('Unknown lossless shared-model storage policy')
    budget = mdz._Budget(wall_seconds)
    work = mdz._work(max_work_bytes)
    from trajectory_codec.mesh import mesh_identity, mesh_topology_envelope

    original_faces = mesh_identity.capture_faces(
        triangles, X.shape[0] if getattr(X, 'ndim', 0) == 3 else 0, max_work_bytes=work
    )
    clock, faces, _ = mdz._inputs(X, times, original_faces, epsilon, work)
    source_reserve = original_faces.nbytes + faces.nbytes + clock.nbytes
    if work - source_reserve < 1 << 20:
        raise MemoryError('Original topology snapshot exhausts portfolio workspace')
    binary, digest = mdz._binary(binary)
    policies = [("MDZ", "trajectory_codec.author.reference_mdz", "adp-full")]
    for label, module, profile in (
        ("model", "trajectory_codec.author.reference_mdz_models", model_profile),
        ("ordering", "trajectory_codec.author.reference_mdz_ordered", ordering_profile),
        ("combined", "trajectory_codec.author.reference_mdz_ordered_models", combined_profile),
        ("basis", "trajectory_codec.author.reference_mdz_models", basis_profile),
        ("rig", "trajectory_codec.author.reference_mdz_models", rig_profile),
    ):
        if profile is not None:
            if profile not in importlib.import_module(module).PROFILES:
                raise ValueError("Unknown frozen hybrid profile")
            policies.append((label, module, profile))
    context = EncodingWork(
        X.shape,
        len(faces),
        work - source_reserve,
        reuse=reuse_work,
        ordering=ordering_profile is not None or combined_profile is not None,
        topology_storage=topology_storage,
    )
    started = time.monotonic()
    best = None
    rows = []
    if native_witness is not None:
        try:
            if not isinstance(native_witness, bytes) or len(native_witness) > 38 << 20:
                raise ValueError("Expected a bounded native witness")
            identity = _metadata(native_witness)
            witness_kind = (
                identity.get('inner_kind')
                if identity['kind'] == mesh_topology_envelope.KIND
                else identity['kind']
            )
            if witness_kind not in ('fixed-topology-mesh', 'fixed-topology-mesh-graph'):
                raise ValueError('Native witness must use a native mesh mode')
            # Original uint32 native packets already preserve this dtype. A
            # noncanonical original gets its counted identity framing first.
            witness = (
                native_witness
                if original_faces.dtype.str == '<u4'
                and identity['kind'] != mesh_topology_envelope.KIND
                else mesh_topology_envelope.wrap(
                    native_witness, original_faces, max_work_bytes=work - source_reserve
                )
            )
            metrics = _audit(
                X,
                clock,
                original_faces,
                epsilon,
                witness,
                binary,
                budget,
                work - source_reserve,
                normal_diagnostics=False,
                context=context,
            )
            metrics.update(retained_packet_owned=witness is not native_witness)
            rows.append(
                dict(
                    label='native-witness',
                    status='pass',
                    complete_bytes=len(witness),
                    metrics=metrics,
                )
            )
            best = (witness, metrics, 'native-witness')
        except (ValueError, MemoryError, RuntimeError) as error:
            rows.append(
                dict(label="native-witness", status="failed", complete_bytes=None, error=str(error))
            )
    for label, module, profile in policies:
        attempts = []
        model_options = (
            {'model_storage': model_storage}
            if label in ('model', 'combined', 'basis', 'rig')
            else {}
        )
        while True:
            wall, cpu = budget.remaining()
            retained_bytes = (
                len(best[0])
                if best is not None
                and best[1].get('retained_packet_owned', best[2] != 'native-witness')
                else 0
            )
            member_work = context.member_work() - retained_bytes
            reservation_active = context.enabled
            before = context.snapshot()
            attempt_started = time.monotonic()
            result = None
            failure = None
            dominance = None
            retry = False
            byte_limit = len(best[0]) if prune_dominated and best is not None else None
            try:
                if member_work < 1 << 20:
                    raise MemoryError(
                        'Retained packet/cache leave less than 1 MiB member workspace'
                    )
                codec = importlib.import_module(module)
                if prune_dominated:
                    attempt_cpu = budget.cpu()
                    blob, metrics = codec._encode_payload(
                        X,
                        clock,
                        faces,
                        epsilon,
                        binary=binary,
                        profile=profile,
                        max_work_bytes=member_work,
                        wall_seconds=min(wall, cpu),
                        _context=context,
                        _max_bytes=byte_limit,
                        **model_options,
                    )
                    if (
                        not isinstance(blob, bytes)
                        or not 0 < len(blob) <= 42 << 20
                        or not isinstance(metrics, dict)
                    ):
                        raise ValueError('Reference failed bounded private-payload contract')
                    # Private bytes are lower bounds on final transported
                    # bytes. Form complete identity framing before exact
                    # dominance and source acceptance; rank only these bytes.
                    inner_bytes = len(blob)
                    framing_started = time.monotonic()
                    blob = mesh_topology_envelope.wrap(
                        blob, original_faces, max_work_bytes=member_work
                    )
                    framing_seconds = time.monotonic() - framing_started
                    context.check_bound(len(blob), byte_limit, 'complete-transported-candidate')
                    left, cpu = budget.remaining()
                    blob, metrics = mesh_identity.finalize(
                        blob,
                        X,
                        clock,
                        original_faces,
                        epsilon,
                        binary=binary,
                        max_work_bytes=member_work,
                        wall_seconds=min(left, cpu),
                        normal_diagnostics=False,
                        metrics=metrics,
                        audit_counter=context.increment,
                    )
                    metrics.update(
                        inner_bytes=inner_bytes,
                        topology_identity_bytes=len(blob) - inner_bytes,
                        topology_framing_seconds=metrics['topology_framing_seconds']
                        + framing_seconds,
                        retained_packet_owned=True,
                    )
                    metrics.update(
                        execution_counters=context.delta(before),
                        total_including_author_child_cpu_seconds=budget.cpu() - attempt_cpu,
                    )
                else:
                    # Keep the eager public-member path as a controlled
                    # ablation. It audits every complete candidate as before.
                    blob, metrics = codec.encode_candidate(
                        X,
                        clock,
                        original_faces,
                        epsilon,
                        binary=binary,
                        profile=profile,
                        max_work_bytes=member_work,
                        wall_seconds=min(wall, cpu),
                        normal_diagnostics=False,
                        _context=context,
                        **model_options,
                    )
                if (
                    not isinstance(blob, bytes)
                    or not 0 < len(blob) <= 42 << 20
                    or not isinstance(metrics, dict)
                    or not metrics.get('audit_passed')
                    or not metrics.get('full_coverage')
                    or not math.isfinite(metrics['max_error'])
                    or metrics['max_error'] > epsilon
                    or metrics['complete_bytes'] != len(blob)
                ):
                    raise ValueError('Reference failed complete-packet contract')
                result = (blob, metrics)
            except DominatedPayload as error:
                if (
                    byte_limit is None
                    or type(error.lower_bound) is not int
                    or type(error.byte_limit) is not int
                    or error.byte_limit != byte_limit
                    or not 0 < error.byte_limit <= error.lower_bound
                ):
                    failure = dict(
                        type='ValueError',
                        error='Invalid byte-dominance evidence without an accepted incumbent',
                    )
                else:
                    dominance = dict(
                        lower_bound=error.lower_bound,
                        byte_limit=error.byte_limit,
                        stage=error.stage,
                        accepted_incumbent_bytes=byte_limit,
                        bound_scope='complete-transported-candidate-lower-bound',
                    )
            except MemoryError as error:
                failure = dict(type=type(error).__name__, error=str(error))
                retry = reservation_active
            except (ValueError, RuntimeError) as error:
                failure = dict(type=type(error).__name__, error=str(error))
            # No exception object/traceback survives this point. A bounded retry
            # releases failed allocations and retains the same outer deadline.
            status = (
                'dominated'
                if dominance is not None
                else ('pass' if result is not None else 'failed')
            )
            attempts.append(
                dict(
                    status=status,
                    max_work_bytes=member_work,
                    retained_packet_bytes=retained_bytes,
                    seconds=time.monotonic() - attempt_started,
                    execution_counters=context.delta(before),
                    **(dominance or failure or {}),
                )
            )
            if retry:
                blob = None
                metrics = None
                result = None
                context.clear(
                    'member ' + label + ' needs original workspace: ' + failure['error'],
                    fallback=True,
                )
                budget.remaining()
                continue
            if dominance is not None:
                rows.append(
                    dict(
                        label=label,
                        profile=profile,
                        status='dominated',
                        complete_bytes=None,
                        audit_passed=False,
                        audit_status='not-source-audited-byte-dominated',
                        **dominance,
                        attempts=attempts,
                    )
                )
            elif result is None:
                rows.append(
                    dict(
                        label=label,
                        profile=profile,
                        status='failed',
                        complete_bytes=None,
                        error=failure['error'],
                        attempts=attempts,
                    )
                )
            else:
                blob, metrics = result
                rows.append(
                    dict(
                        label=label,
                        profile=profile,
                        status='pass',
                        complete_bytes=len(blob),
                        metrics=metrics,
                        attempts=attempts,
                    )
                )
                if best is None or len(blob) < len(best[0]):
                    best = (blob, metrics, label)
            # Keep only the chosen packet. Metrics in the ledger contain no arrays.
            blob = None
            metrics = None
            result = None
            break
        budget.remaining()
    if best is None:
        raise ValueError("No portfolio member passed the complete source audit: " + str(rows))
    if mdz._binary(binary)[1] != digest:
        raise ValueError("MDZ binary changed during selection")
    blob, metrics, label = best
    # Drop request-local arrays before the final whole-source normal diagnostic.
    # Every accepted incumbent has already passed its own fresh XYZ audit;
    # byte-dominated private work has no accepted source-audit status.
    context.clear('selection complete')
    final_work = (
        work
        - source_reserve
        - (len(blob) if metrics.get('retained_packet_owned', label != 'native-witness') else 0)
    )
    if normal_diagnostics:
        if final_work < 1 << 20:
            raise MemoryError("Retained winner exhausted final audit workspace")
        final = _audit(
            X, clock, original_faces, epsilon, blob, binary, budget, final_work, context=context
        )
        metrics = dict(metrics, **final)
    return blob, dict(
        metrics,
        selected_label=label,
        candidates=rows,
        selection_rule="Smallest complete passing archive; byte ties retain earlier candidate",
        external_decoder_required=label != "native-witness",
        portfolio_wrapper_bytes=0,
        model_storage=model_storage,
        normal_diagnostics_performed=normal_diagnostics,
        final_audit_work_bytes=final_work,
        source_identity_snapshot_bytes=source_reserve,
        reuse_work_requested=reuse_work,
        prune_dominated_requested=prune_dominated,
        execution_counters=context.snapshot(),
        cache_reserved_bytes=context.reserved_bytes,
        cache_events=context.events,
        portfolio_encode_seconds=time.monotonic() - started,
        total_including_author_child_cpu_seconds=budget.cpu() - budget.start_cpu,
    )

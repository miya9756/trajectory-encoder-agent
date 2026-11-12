"""Static, evidence-derived report for shared spatial and temporal trajectories.

Inputs are explicit formal benchmark JSON files. Calibration-only input produces
a prominently marked development report, never a blind-test claim.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import html
import json
import math
import os
from pathlib import Path

from . import analyze

OLD = ('delta', 'field-predict', 'greedy-mixed', 'dp-mixed', 'pca')
NEW = ('spatial-anchors', 'spatial-basis', 'affine-field', 'auto-spatiotemporal')
METHODS = OLD + NEW
MIDDLE = {'pixels': 0.5, 'meters': 0.01, 'units': 0.01}


def h(value):
    return html.escape(str(value), quote=True)


def n(value, digits=2):
    return (
        '—'
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(value)
        else f'{value:,.{digits}f}'
    )


def table(headers, rows):
    return (
        '<div class="scroll"><table><thead><tr>'
        + ''.join('<th>' + h(x) + '</th>' for x in headers)
        + '</tr></thead><tbody>'
        + ''.join(
            '<tr>' + ''.join('<td>' + str(x) + '</td>' for x in row) + '</tr>' for row in rows
        )
        + '</tbody></table></div>'
    )


def gains(summaries, measurements):
    """Compare against a stronger per-clip old-family oracle, using true sums."""
    output = []
    rows_by_group = defaultdict(list)
    for row in measurements:
        rows_by_group[row['split'], row['dataset'], row['epsilon'], row['threads']].append(row)
    for summary in summaries:
        if not summary['eligible']:
            continue
        key = summary['split'], summary['dataset'], summary['epsilon'], summary['threads']
        rows = rows_by_group[key]
        by_method = defaultdict(dict)
        ambiguous = False
        for row in rows:
            if row['measurement_eligible'] and row['run_eligible']:
                if row['case'] in by_method[row['method']]:
                    ambiguous = True
                by_method[row['method']][row['case']] = row
        if ambiguous:
            continue
        if any(method not in by_method for method in OLD):
            continue
        case_set = set(by_method[OLD[0]])
        if any(set(by_method[method]) != case_set for method in OLD):
            continue
        target = by_method[summary['method']]
        if set(target) != case_set:
            continue
        per_case = {
            case: min(OLD, key=lambda method: by_method[method][case]['encoded_bytes'])
            for case in sorted(case_set)
        }
        oracle = sum(by_method[method][case]['encoded_bytes'] for case, method in per_case.items())
        fixed_sizes = {
            method: sum(row['encoded_bytes'] for row in by_method[method].values())
            for method in OLD
        }
        fixed = min(OLD, key=lambda method: fixed_sizes[method])
        size = summary['encoded_bytes_successful_only']
        if sum(row['encoded_bytes'] for row in target.values()) != size:
            continue
        output.append(
            dict(
                split=summary['split'],
                dataset=summary['dataset'],
                units=summary['units'],
                epsilon=summary['epsilon'],
                method=summary['method'],
                threads=summary['threads'],
                cases=len(case_set),
                encoded_bytes=size,
                old_five_oracle_bytes=oracle,
                gain_over_old_five_oracle=oracle / size,
                fraction_saved_vs_oracle=1 - size / oracle,
                best_fixed_old_method=fixed,
                best_fixed_old_bytes=fixed_sizes[fixed],
                gain_over_best_fixed_old=fixed_sizes[fixed] / size,
                old_oracle_selection_counts=dict(Counter(per_case.values())),
            )
        )
    return output


def _stats(rows):
    sums = Counter()
    modes = Counter()
    selected = Counter()
    for row in rows:
        selected[row.get('selected_method') or row['method']] += 1
        stats = row.get('spatial_stats') or row.get('backend_details', {}).get('stats', {})
        for key, value in stats.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                sums[key] += value
        for key in ('selected', 'selected_rank', 'residual_modes'):
            for mode, count in stats.get(key, {}).items():
                modes[key + ':' + str(mode)] += count
    return dict(sums), dict(modes), dict(selected)


STYLE = '''body{font:17px/1.6 system-ui,sans-serif;max-width:1180px;margin:36px auto;padding:0 24px;color:#19313d;background:#fafcfd}h1{font-size:2.4em;line-height:1.15}h2{margin-top:2em}pre{padding:18px;background:#edf2f5;overflow:auto;border-radius:9px;font:14px/1.65 ui-monospace,monospace}code{font:14px ui-monospace,monospace}.note{background:#edf7fa;border-left:4px solid #19799d;padding:18px}.warn{background:#fff3df;border-color:#b36c00}.small,figcaption{font-size:14px;color:#536773}table{border-collapse:collapse;width:100%;font-size:14px;margin:18px 0}th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #ccd8e0}th{background:#e8f0f5}th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}a{color:#066e91}figure{margin:24px 0}img{max-width:100%;height:auto}.hero{display:flex;gap:14px;flex-wrap:wrap}.hero div{background:white;border:1px solid #cfdae0;border-radius:9px;padding:16px;min-width:160px}.hero b{display:block;font-size:1.8em;color:#066e91}@media print{body{font-size:11pt;margin:0}pre,table,figure{break-inside:avoid}}'''


def render(inputs, output, assets=None, plots=False, acceptance=None):
    output = Path(output)
    assets = Path(assets) if assets else output.parent / 'spatiotemporal-results'
    result = analyze.analyze(inputs, assets, plots=plots)
    runs, measurements, issues = analyze.inspect_runs(inputs)
    summaries = result['dataset_summaries']
    eligible = [s for s in summaries if s['eligible']]
    gain_rows = gains(summaries, measurements)
    (assets / 'baseline-gains.json').write_text(json.dumps(gain_rows, indent=2) + '\n')
    analyze._write_csv(assets / 'baseline-gains.csv', gain_rows)
    blind = any(r['split'] == 'heldout' and r['eligible'] for r in runs)
    stage = 'heldout' if blind else 'calibration'
    stage_rows = [r for r in measurements if r['split'] == stage]
    full = blind and not issues

    def link(name):
        return h(os.path.relpath(assets / name, output.parent))

    def figure(name, caption):
        return (
            f'<figure><img src="{link(name)}" alt="{h(caption)}"><figcaption>{h(caption)}</figcaption></figure>'
            if name in result.get('plots', [])
            else ''
        )

    body = [
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Shared motion and temporal residual compression</title><style>{STYLE}</style>',
        '<header><p>Fit Outline · spatiotemporal codec experiment</p><h1>Shared motion curves with temporal residuals</h1><p>A bounded, self-contained representation for dense trajectories.</p></header>',
    ]
    if not blind:
        body.append(
            '<p class="note warn"><b>Calibration-only development report.</b> These cases were used to develop the models and choose settings. No fresh held-out performance is claimed. The frozen new holdout remains separate.</p>'
        )
    if issues:
        body.append(
            f'<p class="note warn">The analyzer detected {len(issues)} contract issue(s). Ineligible runs remain in the evidence and are excluded from gains. See <a href="{link("analysis.json")}">analysis checks</a>.</p>'
        )
    passed = sum(r['measurement_eligible'] for r in stage_rows)
    body.append(
        f'<div class="hero"><div><b>{len({r["method"] for r in stage_rows})}</b>methods in this stage</div><div><b>{passed:,}/{len(stage_rows):,}</b>decoded sample audits passed</div><div><b>2 GiB</b>configured process address-space ceiling</div></div>'
    )
    acceptance_path = Path(acceptance) if acceptance else assets / 'acceptance.json'
    if acceptance_path.is_file():
        acceptance_record = json.loads(acceptance_path.read_text())
        if acceptance_record.get('passed'):
            accepted_hashes = set(acceptance_record.get('input_sha256', {}).values())
            if any(
                hashlib.sha256(Path(path).read_bytes()).hexdigest() not in accepted_hashes
                for _, path in inputs
            ):
                raise ValueError('Acceptance artifact refers to different benchmark input bytes')
        if acceptance_path.resolve() != (assets / 'acceptance.json').resolve():
            (assets / 'acceptance.json').write_bytes(acceptance_path.read_bytes())
        body.append(
            f'<p class="note{ "" if acceptance_record.get("passed") else " warn"}"><b>End-to-end acceptance: {"passed" if acceptance_record.get("passed") else "not passed"}.</b> The predeclared target requires at least 10% fewer bytes than the per-clip old-five oracle in one complete real middle-tolerance group, genuine shared motion, every decoded contract check, bounded resources, and complete matching one/eight-worker scale packets. <a href="{link("acceptance.json")}">Acceptance evidence</a>.</p>'
        )
    body += [
        '<h2>1. What changes from independent trajectory compression?</h2>',
        '<p>Nearby tracks often share motion. Storing one complete curve for every track repeats that information. This codec stores a small model for a spatial block, then stores only the corrections needed by individual tracks. Both the shared motion and the corrections can use temporal spline segments.</p>',
        '<pre>Xₘ(t) ≈ Pₘ(t) + Rₘ(t)\nPₘ(t) = decoded shared-motion predictor\nRₘ(t) = individual residual trajectory</pre>',
        '<p>The initial positions, spatial coefficients or assignments, shared temporal controls, active residual tracks, residual records, fallbacks, timestamps, visibility and headers are all stored in the packet. The decoder needs no original trajectory or external trained model. Actual bytes determine whether the extra spatial model was worthwhile.</p>',
        '<h3>The ideal optimization problem</h3><p>Fix the decoder and file format, so source data cannot be hidden in a different decoder. The ideal objective is to choose the smallest complete packet subject to reconstruction and resource constraints:</p>',
        '<pre>minimize     byte_length(packet)\nsubject to   max_visible ‖X − cast_source_dtype(decode(packet))‖₂ ≤ ε\n             decoded timestamps = source timestamps exactly\n             decoded visibility = source visibility exactly\n             encode/decode obey declared RAM, worker, CPU and trial bounds</pre>',
        '<p>This states the storage goal, but does not supply an efficient global solver. Model structure, control quantization, residual layout and contextual entropy coding interact. The following bounded heuristics search useful portions of that space; the measured final packet and independent decoded-position test decide the outcome.</p>',
        '<h2>2. Three bounded spatial predictors</h2>',
        '<p><b>Anchors.</b> A block chooses a small set of representative motion curves. Each track is assigned to an anchor or a stored weighted blend. Representative curves use a temporal codec. The motion is rebased at each track’s first visible time, so a track does not inherit an unrelated initial position.</p>',
        '<pre>Pₘ(t) = ŝₘ + Σₖ wₘₖ [ĝₖ(t) − ĝₖ(tₘ,first)]</pre>',
        '<p><b>Spatial basis.</b> A low-rank factorization provides shared temporal basis curves and per-track weights. Weights and basis curves are serialized before their combined prediction is evaluated. A bounded rank list and weight formats are tried; seeds plus residuals provide the fallback.</p>',
        '<p><b>Affine field.</b> A time-varying translation or affine function of the stored initial position predicts motion in a local block. In D dimensions the affine model needs D+1 shared coefficient curves. Centering and scaling its features improve numerical conditioning; error is still checked in original position units.</p>',
        '<pre>Fₘ = [1, normalized stored seed coordinates]\nPₘ(t) = ŝₘ + Fₘ [Ĉ(t) − Ĉ(tₘ,first)]</pre>',
        '<p>A useful geometric example is a rigid 3D scene viewed by a moving camera. With a common reference time, ideal point positions satisfy Xₘ(t)=R(t)Xₘ(0)+b(t): many tracks share the same rotation and translation. An affine field can represent that relationship using a few coefficient curves. Different objects, observation noise and varying first-visible times require corrections. This is a mathematical explanation of a possible benefit, rather than a measured identification of static objects in these clips.</p>',
        '<p>The configured automatic profile tries six candidates: delta, field prediction, greedy mixed splines, fast anchors, affine fields and a spatial basis. It independently decodes and audits every candidate and returns the smallest complete packet unchanged. Its encoder time includes all trials, with no selector header added to the winner. DP and PCA remain separate comparators because their runtime can dominate a per-packet selector. Thus the six-candidate selector is distinct from the nine-method comparison and the stronger old-five storage oracle. Standalone anchors use their frozen broad profile; automatic and scale anchors use the separately frozen fast profile.</p>',
        '<p><b>Optimization scope.</b> Spatial partitions, representative selection, SVD/affine proposals and candidate grids are heuristics. Within a block, model selection uses a compressed component-size proxy that excludes common outer records; this is not a global optimization of the final field bitstream. Only the top-level automatic selector measures the complete configured candidate packets and returns their actual minimum. The DP comparator is exact only for its finite proposals and additive pre-entropy record cost. No globally optimal spatiotemporal compression claim is made.</p>',
        '<h3>Encoder and decoder, step by step</h3>',
        '<pre>ENCODE one bounded packet\n  Find each track’s first visible position; sort seeds by Morton order.\n  Divide that order into bounded spatial blocks.\n  For each block and each permitted model trial:\n    Store seeds, model weights/assignments, and shared temporal curves.\n    Decode those stored records to obtain the actual predictor P.\n    Form residual R = source X − decoded P on visible samples.\n    Try the permitted delta / temporal-spline residual codecs.\n    Omit accurate zero-residual tracks; retain raw source fallback.\n    Audit cast_source(P + decoded residual) against source X.\n    Keep the smallest block candidate by its counted size proxy.\n  Store block offsets and the sorted-to-original track permutation; add exact times and mask.\n  Compress the complete arrays with outer Zstd-3.\n  Independently decode and audit the complete packet.\n  Automatic mode repeats this for its configured codec candidates,\n    then returns the smallest audited complete packet unchanged.\n\nDECODE\n  Validate packet sizes, metadata, block offsets and track permutation.\n  For each stored block:\n    Decode seeds and shared motion; rebuild the same predictor P.\n    Decode the active residuals or original-coordinate fallback.\n    Add predictor and residual, then scatter tracks to original order.\n  Cast to source dtype; restore the exact visibility and timestamps.\n  Emit NaN at invisible positions.</pre>',
        '<h3>How work and memory grow</h3>',
        '<p>Let M be tracks in one packet, T its samples, D its coordinate dimension, B the local block size and K the bounded number of shared curves. Seed sorting costs roughly O(M log M); it stores O(MD) values. Anchor assignment compares tracks with a bounded representative set, roughly O(BKTD) per block; trying all anchor pairs for blends costs O(BK²TD). An affine field solves small systems with at most D+1 features at each time. The block SVD is more expensive: for a B-by-(TD) matrix it costs approximately O(B·TD·min(B,TD)), with block-sized factor storage. B is capped at 256, so none of these operations forms a global M-by-M matrix.</p>',
        '<p>Temporal fitting must still evaluate candidate intervals. With only W-step local intervals, fitting/scanning them is roughly O(TW²) per curve; the additional long-interval proposals can contribute O(T²) work. For short runs, exhaustive interval testing can be cubic in T. Explicit frame, candidate, sample-evaluation and trial limits keep this finite; the method does not promise linear runtime for an arbitrarily long track. Peak arrays depend on the bounded packet, local block and worker scratch. The CLI streams bounded batches; adding more tracks increases total work without retaining the entire field in memory.</p>',
        '<h2>3. Why the composed error test is valid</h2>',
        '<p>The predictor used for residual fitting is reconstructed from the exact stored model, including quantized seeds, weights and compressed shared curves. Define the residual against that decoded predictor, rather than against an ideal uncompressed model:</p>',
        '<pre>Rₘ(t) = Xₘ(t) − Pₘ(t)\nDecoded position = cast_source_dtype(Pₘ(t) + R̂ₘ(t))\nAccept only if max_visible ‖Xₘ(t) − decoded_position‖₂ ≤ ε</pre>',
        '<p>In exact arithmetic the shared model cancels: X−(P+R̂)=R−R̂. Floating-point subtraction, addition and source casting can change that reasoning near a threshold, so the implementation checks the actual final sum after casting. A nominal residual tolerance is a proposal setting, not the final certificate. Nonfinite or unsuccessful corrections fall back to original source coordinates. A track with sufficiently accurate prediction can omit its residual; its visibility is still retained exactly.</p>',
        '<p>The guarantee covers original visible sample times only. It does not certify unknown motion between samples, derivatives, collisions or trajectory topology. Invisible physical coordinates are excluded equally from all methods and raw baselines.</p>',
        '<h2>4. Frozen data and fair comparisons</h2>',
        '<p>Calibration reuses the old six clips. The new blind holdout contains twelve previously unused source files: six Kubric 2D clips and two clips each from TAPVid-3D ADT, PStudio and DriveTrack. Filename-SHA ranking selects them after every previously used calibration, quality and scale file; complete source hashes verify disjointness. No motion, visibility or compression score selects an example. The local ADT clips share a parent scene, so independent-scene generalization is not established.</p>',
        '<p>All tracks, sample times and visibility bits are retained. Kubric stores x/y pixels plus visibility, not XYZ. TAPVid-3D coordinates are in meters. Explicit float32 reference conversion matches the previous study; its source rounding is recorded separately. Fixed tolerances are 0.1/0.5/1 pixels and 0.001/0.01/0.05 meters. The fresh-holdout runner refuses codec evaluation until a calibration-only options/selection artifact is frozen.</p>',
        '<p>The older comparison family is delta, field prediction, greedy mixed splines, DP mixed splines and PCA. The strong storage reference is a <b>per-clip oracle</b>: for each clip and tolerance, take the smallest complete packet among those five, then sum bytes across the clips. Reported gains divide that sum by the new method’s sum. This is stronger than comparing only with a weak fixed baseline. Oracle selection itself has no measured encoder throughput in this table.</p>',
    ]
    body.append(
        f'<h2>5. {"Fresh held-out" if blind else "Calibration development"} measurements</h2>'
    )
    gains_lookup = {
        (r['split'], r['dataset'], r['epsilon'], r['method'], r['threads']): r for r in gain_rows
    }
    for dataset in ('kubric', 'adt', 'pstudio', 'drivetrack'):
        selected = [
            r
            for r in eligible
            if r['split'] == stage
            and r['dataset'] == dataset
            and r['epsilon'] == MIDDLE.get(r['units'])
        ]
        if not selected:
            continue
        threads = min(r['threads'] for r in selected)
        selected = [r for r in selected if r['threads'] == threads]
        lookup = {r['method']: r for r in selected}
        example = selected[0]
        body.append(
            f'<h3>{h(dataset)} · ε={example["epsilon"]:g} {h(example["units"])} · {threads} allowed workers</h3>'
        )
        rows = []
        for method in METHODS:
            row = lookup.get(method)
            if not row:
                continue
            gain = gains_lookup.get((stage, dataset, row['epsilon'], method, threads), {})
            rows.append(
                [
                    f'<code>{h(method)}</code>',
                    n(row['encoded_bytes_successful_only'] / 1024, 1),
                    n(row['ratio_successful_only']) + '×',
                    n(gain.get('gain_over_old_five_oracle')) + '×',
                    n(100 * gain.get('fraction_saved_vs_oracle', 0), 1) + '%',
                    f'{row["max_error_successful_only"]:.5g}',
                    n(row['encode_seconds'], 3),
                    n(row['decode_seconds'], 3),
                ]
            )
        body.append(
            table(
                (
                    'Method',
                    'Packet KiB',
                    'Raw ratio',
                    'Gain vs old oracle',
                    'Bytes saved vs oracle',
                    'Max error',
                    'Encode s',
                    'Decode s',
                ),
                rows,
            )
        )
    body.append(
        f'<p class="small">Gain above 1 and positive savings mean fewer bytes than the per-clip best old-family packets; negative savings mean more. Timing sums measured codec wall time across the same clips. All tolerances, individual cases, failures and source identities remain in <a href="{link("measurements.csv")}">measurements.csv</a>, <a href="{link("dataset-summary.csv")}">dataset-summary.csv</a> and <a href="{link("baseline-gains.csv")}">baseline-gains.csv</a>. Ratios use actual summed bytes, never arithmetic means of per-clip ratios.</p>'
    )
    for units in ('pixels', 'meters'):
        body.append(
            figure(
                f'{stage}-{units}-ratio_tolerance.png',
                f'{stage}: actual compression ratios by fixed {units} error budget.',
            )
        )
        body.append(
            figure(
                f'{stage}-{units}-speed_ratio.png',
                f'{stage}: rate versus encoding speed at the middle {units} budget.',
            )
        )
    body += [
        '<h2>6. Did the model actually share motion?</h2>',
        '<p>Packet sizes alone cannot establish which representation was used. The table below sums recorded model statistics at the middle budget. A zero-residual track needs no individual correction. Shared-curve and control-vector counts are structural evidence, not an alternative byte metric: seeds, IDs, weights, offsets and all scalar metadata still count in the packet sizes above. A dash means that statistic was not recorded, not zero.</p>',
    ]
    stats_rows = []
    stats_evidence = []
    for dataset in ('kubric', 'adt', 'pstudio', 'drivetrack'):
        for method in NEW:
            selected = [
                r
                for r in measurements
                if r['split'] == stage
                and r['dataset'] == dataset
                and r['method'] == method
                and r['epsilon'] == MIDDLE.get(r['units'])
                and r['measurement_eligible']
                and r['run_eligible']
            ]
            if not selected:
                continue
            # Match the worker count used by the headline quality table; the
            # same tracks in a second parallel run are not additional models.
            workers = min(r['threads'] for r in selected)
            selected = [r for r in selected if r['threads'] == workers]
            counts, modes, selection = _stats(selected)
            shared = counts.get(
                'anchor_curves', counts.get('shared_basis_curves', counts.get('shared_curves'))
            )
            stats_rows.append(
                [
                    h(dataset),
                    f'<code>{h(method)}</code>',
                    n(shared, 0),
                    n(counts.get('anchor_control_points', counts.get('shared_control_points')), 0),
                    n(counts.get('residual_spline_control_points'), 0),
                    n(counts.get('residual_dense_vectors'), 0),
                    n(counts.get('zero_tracks'), 0),
                    h(', '.join(f'{k}:{v}' for k, v in selection.items())),
                ]
            )
            stats_evidence.append(
                dict(
                    stage=stage,
                    dataset=dataset,
                    method=method,
                    counts=counts,
                    modes=modes,
                    selected_methods=selection,
                )
            )
    body.append(
        table(
            (
                'Dataset',
                'Requested codec',
                'Shared curves',
                'Shared controls',
                'Residual spline controls',
                'Dense residual vectors',
                'Zero-residual tracks',
                'Actual packet codec',
            ),
            stats_rows,
        )
    )
    (assets / 'model-statistics.json').write_text(json.dumps(stats_evidence, indent=2) + '\n')
    body.append(
        f'<p class="small">Detailed spatial modes, ranks and residual choices are in <a href="{link("model-statistics.json")}">model-statistics.json</a>. The automatic row reports the actual winning packet codec, which may be an older predictor rather than a spatial model.</p>'
    )
    body += [
        '<h2>7. Scale, CPU and RAM</h2>',
        '<p>Experiments run sequentially, one bounded process at a time. The hard 2 GiB address-space ceiling includes libraries, JIT, buffers and native allocations. The separate 256 MiB packet-work guard is a conservative allocation estimate, not a strict RSS theorem. Hybrid packets accept at most 4,096 frames. Spatial blocks default to 128 tracks and cannot exceed 256; rank and anchor counts cannot exceed eight. No global track-by-track distance matrix is built. BLAS uses one thread; the process is pinned to one through eight allowed CPUs. Process CPU limits and wall checks bound jobs. Every completed measurement is journaled; incomplete runs are ineligible. The million-track stream uses 24-frame Kubric clips and does not establish throughput for million-step trajectories.</p>',
    ]
    resource_rows = []
    for run in runs:
        control = run['resource_controls']
        resource_rows.append(
            [
                h(run['label']),
                str(control.get('threads')),
                n((run.get('peak_rss_bytes') or 0) / 2**20, 1),
                n(control.get('memory_budget_bytes', 0) / 2**20, 0),
                n(run.get('total_cpu_seconds')),
                n(run.get('total_wall_seconds')),
                n(run.get('warmup_wall_seconds')),
                'Eligible' if run['eligible'] else 'Ineligible',
            ]
        )
    body.append(
        table(
            (
                'Run',
                'Allowed workers',
                'Peak RSS MiB',
                'AS budget MiB',
                'Process CPU s',
                'Whole wall s',
                'Warmup wall s',
                'Checks',
            ),
            resource_rows,
        )
    )
    pairs = [p for p in result.get('parallel_pairs', []) if p['same_work_verified']]
    if pairs:
        body.append(
            '<p>Parallel comparisons below verify identical sources, options, packet SHA256 and decoded errors before computing wall-time speedups.</p>'
        )
        body.append(
            table(
                (
                    'Stage',
                    'Method',
                    'Encode 1 s',
                    'Encode 8 s',
                    'Speedup',
                    'Decode 1 s',
                    'Decode 8 s',
                ),
                [
                    [
                        h(p['split']),
                        f'<code>{h(p["method"])}</code>',
                        n(p['one_thread_encode_seconds']),
                        n(p['eight_thread_encode_seconds']),
                        n(p['encode_speedup_8_over_1']) + '×',
                        n(p['one_thread_decode_seconds']),
                        n(p['eight_thread_decode_seconds']),
                    ]
                    for p in pairs
                ],
            )
        )
    else:
        body.append(
            '<p class="note">No complete matching one/eight-worker scale pair is present in these inputs. A million-track speed or size result is not inferred from calibration. A new scale claim requires a complete encode, decode and audit over the preserved 512 distinct clips and 1,048,576 real tracks.</p>'
        )
    body.append(
        figure(
            'process-resources.png',
            'Measured process high-water RSS and CPU/wall totals, including warmup and audits.',
        )
    )
    scale = [s for s in eligible if s['split'] in ('million', 'million_scale')]
    if scale:
        body.append('<h3>Actually processed scale packets</h3>')
        body.append(
            table(
                (
                    'Method',
                    'Workers',
                    'Tracks',
                    'Visible samples',
                    'Packet MiB',
                    'Raw ratio',
                    'Encode s',
                    'Decode s',
                    'Max pixel error',
                ),
                [
                    [
                        f'<code>{h(s["method"])}</code>',
                        str(s['threads']),
                        n(s['tracks_successful_only'], 0),
                        n(s['visible_samples_successful_only'], 0),
                        n(s['encoded_bytes_successful_only'] / 2**20),
                        n(s['ratio_successful_only']) + '×',
                        n(s['encode_seconds']),
                        n(s['decode_seconds']),
                        f'{s["max_error_successful_only"]:.5g}',
                    ]
                    for s in scale
                ],
            )
        )
        body.append(
            '<p class="small">Sizes include all packet headers, models and residual records. They exclude optional outer archive framing: an additional 8-byte packet length per clip and one stream-identity header. No complete old-five oracle is inferred when the scale method list contains only a subset.</p>'
        )
    body += [
        '<h2>8. Limits and reproducibility</h2>',
        '<p>Fifteen fixed-seed diagnostics include coherent motion, affine fields, multiple objects, independent oscillations, noise, irregular times, gaps and empty tracks. They remain separate from real-data results. Low-rank structure is a useful hypothesis, not a property of every motion field. All trial costs, residual fallbacks and negative gains must remain visible. These implemented comparisons do not establish state-of-the-art compression.</p>',
    ]
    body.append(
        figure(
            'synthetic-ratios.png',
            'Synthetic diagnostics are separate from the real quality benchmark.',
        )
    )
    freezes = []
    for label, path in inputs:
        original = json.loads(Path(path).read_text())
        if original.get('frozen_config'):
            freezes.append(
                dict(
                    run=label,
                    frozen_config_sha256=original.get('frozen_config_sha256'),
                    options_file_sha256=original.get('options_file_sha256'),
                    configuration=original['frozen_config'],
                )
            )
    (assets / 'frozen-artifacts.json').write_text(json.dumps(freezes, indent=2) + '\n')
    if freezes:
        body.append(
            f'<p>The exact calibration-only method profiles, selection identity and option digests are in <a href="{link("frozen-artifacts.json")}">frozen-artifacts.json</a>. The runner checks this identity before opening the new holdout to codec fitting.</p>'
        )
    body.append(
        f'<p>Source identities, code fingerprints, frozen option artifacts, full measurements, analysis checks and resource controls accompany this report. Raw third-party trajectories are not redistributed. <a href="{link("analysis.json")}">Analysis JSON</a>.</p></html>'
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(body))
    provenance = dict(
        report_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs=[
            dict(
                label=label,
                path=str(path),
                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            )
            for label, path in inputs
        ],
        report_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        blind_results_present=blind,
        full_report_eligible=full,
        stage=stage,
        issues=issues,
    )
    output.with_suffix('.provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return provenance


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--input', action='append', required=True, help='label=/path/to/result.json'
    )
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--assets', type=Path)
    parser.add_argument(
        '--plots', action='store_true', help='Generate static plots; otherwise code/tables only'
    )
    parser.add_argument(
        '--acceptance',
        type=Path,
        help='Optional harness acceptance JSON; copied and linked with input-hash checks',
    )
    args = parser.parse_args(argv)
    inputs = []
    for value in args.input:
        if '=' not in value:
            parser.error('--input expects label=path')
        label, path = value.split('=', 1)
        if not label or label in {x for x, _ in inputs}:
            parser.error('Labels must be nonempty and unique')
        inputs.append((label, Path(path)))
    result = render(inputs, args.output, args.assets, args.plots, args.acceptance)
    print(
        json.dumps(
            dict(
                output=str(args.output),
                stage=result['stage'],
                blind_results_present=result['blind_results_present'],
                issues=len(result['issues']),
            ),
            indent=2,
        )
    )
    return 0 if not result['issues'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

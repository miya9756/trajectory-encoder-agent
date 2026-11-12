#!/usr/bin/env python3
"""Render saved bounded component evidence; never run compression experiments."""

from __future__ import annotations
import argparse, gzip, hashlib, json, math, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks import component_study as study
from trajectory_common import experiment_runtime as runtime

RATIOS = study.RATIOS
LABELS = {
    'native-auto': 'Native temporal + legacy layouts',
    'native-bitplanes': 'Native temporal + bit planes',
    'native-dp': 'Additive byte DP',
    'native-greedy': 'Greedy mixed',
    'path-rerank': 'Bounded path reranking',
    'sperr-direct': 'Direct authored SPERR',
    'sperr-lattice': 'Lattice + authored SPERR',
    'mdz-lattice-legacy': 'Lattice + MDZ, legacy model',
    'mdz-lattice-bitplanes': 'Lattice + MDZ, packed model',
    'combined-legacy': 'Morton + lattice + MDZ, legacy model',
    'combined-bitplanes': 'Morton + lattice + MDZ, packed model',
}


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    if path.suffix == '.gz':
        raw = gzip.decompress(raw)
    return json.loads(raw)


def compact(report):
    mode = report['protocol']['mode']
    p = report['protocol']
    samples = p['samples']
    if (
        report['status'] != 'complete'
        or not report['source_unchanged']
        or not report['evidence_unchanged']
    ):
        raise ValueError('Need a completed frozen component study')
    if p['definitions'] != study.definitions(mode) or p['evaluation_epsilon_ratios'] != list(
        RATIOS
    ):
        raise ValueError('Component definitions/error bounds differ')
    if (
        study.select_profiles(report['rows'], samples, study.definitions(mode))
        != report['selections']
    ):
        raise ValueError('Recorded calibration choice differs from calibration-only pooled bytes')
    rows = report['rows']
    seen = set()
    for row in rows:
        key = (row['method'], row['profile'], row['sample_id'], row['epsilon_ratio'])
        if key in seen:
            raise ValueError('Duplicate measured component trial')
        seen.add(key)
        if row['status'] == 'pass':
            a = row['independent_audit']
            if not a['audit_passed'] or not a['full_coverage'] or a['max_error'] > row['epsilon']:
                raise ValueError('Unaudited or inaccurate candidate')
    aggregates = [
        study.aggregate(
            rows, samples, m, report['selections'][m]['profile'], ratio, pilot=mode == 'pilot'
        )
        for m in study.definitions(mode)
        for ratio in RATIOS
    ]
    key = lambda x: (x['method'], x['profile'], x['epsilon_ratio'])
    if sorted(aggregates, key=key) != sorted(report['aggregates'], key=key):
        raise ValueError('Saved aggregate differs from independently recomputed totals')
    return dict(
        mode=mode,
        selections=report['selections'],
        aggregates=aggregates,
        measured_trials=len(rows),
        failed_trials=[
            {
                k: r.get(k)
                for k in (
                    'trial_id',
                    'method',
                    'profile',
                    'sample_id',
                    'epsilon_ratio',
                    'status',
                    'error_type',
                    'error',
                )
            }
            for r in rows
            if r['status'] != 'pass'
        ],
        elapsed_seconds=report['elapsed_seconds'],
        limits=p['limits'],
        raw_bytes=aggregates[0]['raw_bytes'],
        all_evaluation_passed=report['all_evaluation_passed'],
    )


def selected_rows(report, method):
    profile = report['selections'][method]['profile']
    return {
        (r['sample_id'], r['epsilon_ratio']): r
        for r in report['rows']
        if r['split'] == 'evaluation' and r['method'] == method and r['profile'] == profile
    }


def summary(reports, history):
    out = dict(
        schema=1,
        modes={m: compact(r) for m, r in reports.items()},
        paired={},
        historical_portfolio={},
        historical_direct_mdz=history['aggregates']['Direct authored MDZ'],
    )
    identities = []
    for r in reports.values():
        identities.append(
            [
                {
                    k: s[k]
                    for k in ('id', 'split', 'shape', 'initial_bbox_diagonal', 'prepared_files')
                }
                for s in r['protocol']['samples']
            ]
        )
    if any(x != identities[0] for x in identities[1:]):
        raise ValueError('Studies used different clips, normalization or prepared arrays')
    for mode, before, after in [
        ('packing', 'native-auto', 'native-bitplanes'),
        ('pilot', 'native-dp', 'path-rerank'),
        ('sperr', 'sperr-direct', 'sperr-lattice'),
        ('models', 'mdz-lattice-legacy', 'mdz-lattice-bitplanes'),
        ('models', 'combined-legacy', 'combined-bitplanes'),
    ]:
        groups = out['modes'][mode]['aggregates']
        a = {x['epsilon_ratio']: x for x in groups if x['method'] == before}
        b = {x['epsilon_ratio']: x for x in groups if x['method'] == after}
        pairs = []
        for ratio in RATIOS:
            old, new = a[ratio], b[ratio]
            complete = old['comparison_complete'] and new['comparison_complete']
            pairs.append(
                dict(
                    epsilon_ratio=ratio,
                    before=before,
                    after=after,
                    complete=complete,
                    bytes_before=old['complete_bytes'],
                    bytes_after=new['complete_bytes'],
                    reduction_percent=100 * (1 - new['complete_bytes'] / old['complete_bytes'])
                    if complete
                    else None,
                    cpu_increase_percent=100
                    * (new['total_cpu_seconds'] / old['total_cpu_seconds'] - 1)
                    if complete
                    and old['total_cpu_seconds']
                    and new['total_cpu_seconds'] is not None
                    else None,
                )
            )
        out['paired'][mode if mode != 'models' else after] = pairs
    pilot = reports['pilot']
    wins = selected_rows(pilot, 'path-rerank')
    cases = []
    for key, r in wins.items():
        if r['status'] != 'pass':
            continue
        m = r['metrics']
        best_seed = min(s['complete_bytes'] for s in m['baseline_witnesses'])
        cases.append(
            dict(
                sample_id=key[0],
                epsilon_ratio=key[1],
                complete_bytes=r['complete_bytes'],
                best_seed_bytes=best_seed,
                extra_path_bytes_saved=best_seed - r['complete_bytes'],
                chosen_witness=m['chosen_witness'],
                selected_path_ranks=m['chosen_path_ranks'],
                executed_packet_trials=m['search']['executed_packet_trials'],
                duplicate_proposals=m['search']['duplicate_path_proposals'],
                preentropy_bytes=m['preentropy_bytes'],
                segments=m['segments'],
                stored_control_vectors=m['stored_control_vectors'],
            )
        )
        if r['complete_bytes'] > best_seed:
            raise ValueError('Reranker discarded a smaller audited seed witness')
    out['allocation_cases'] = cases
    out['allocation_gain_beyond_seeds'] = {
        str(q): sum(c['extra_path_bytes_saved'] for c in cases if c['epsilon_ratio'] == q)
        for q in RATIOS
    }
    samples = {s['id']: s for s in reports['packing']['protocol']['samples']}
    fresh = []
    for mode in ('packing', 'sperr', 'models'):
        for method in reports[mode]['selections']:
            for r in selected_rows(reports[mode], method).values():
                if r['status'] == 'pass':
                    fresh.append(r)
    for q in RATIOS:
        historical = [r for r in history['winners'] if r['epsilon_ratio'] == q]
        ids = {s['id'] for s in samples.values() if s['split'] == 'evaluation'}
        if len(historical) != 6 or {r['sample_id'] for r in historical} != ids:
            raise ValueError('Historical five-family cases differ')
        winners = []
        for old in historical:
            options = [
                dict(
                    label='historical/' + old['winner'],
                    bytes=old['complete_bytes'],
                    rms=old['rms_error'],
                    sample_id=old['sample_id'],
                )
            ]
            options.extend(
                dict(
                    label=r['method'],
                    bytes=r['complete_bytes'],
                    rms=r['independent_audit']['rms_error'],
                    sample_id=r['sample_id'],
                )
                for r in fresh
                if r['sample_id'] == old['sample_id'] and r['epsilon_ratio'] == q
            )
            winners.append(min(options, key=lambda r: r['bytes']))
        old_bytes = sum(r['complete_bytes'] for r in historical)
        size = sum(r['bytes'] for r in winners)
        out['historical_portfolio'][str(q)] = dict(
            historical_bytes=old_bytes,
            expanded_storage_oracle_bytes=size,
            reduction_percent=100 * (1 - size / old_bytes),
            new_component_wins=sum(not r['label'].startswith('historical/') for r in winners),
            winners=winners,
            scope='Storage-only finite envelope of audited historical winners plus new complete-field candidates; no missing historical search CPU is fabricated',
        )
    return out


def archive_inputs(dirs, dest):
    dest.mkdir(parents=True, exist_ok=True)
    sources = {}
    files = {}
    for mode, directory in dirs.items():
        for name, label in [
            ('report.json', 'report'),
            ('protocol.json', 'protocol'),
            ('calibration-selection.json', 'calibration'),
        ]:
            p = directory / name
            target = dest / f'{mode}-{label}.json.gz'
            target.write_bytes(gzip.compress(p.read_bytes(), mtime=0))
            files[target.name] = dict(
                uncompressed_sha256=runtime.sha(p), stored_sha256=runtime.sha(target)
            )
        source = directory / 'measured-source.zip'
        digest = runtime.sha(source)
        if digest not in sources:
            name = 'measured-source.zip' if not sources else f'measured-source-{mode}.zip'
            shutil.copyfile(source, dest / name)
            sources[digest] = name
        files[mode + '-source'] = dict(path=sources[digest], sha256=digest)
    runtime.dump(dest / 'manifest.json', dict(schema=1, files=files))
    return files


def paired_proof(path, mode, directory):
    proof = read(path)
    expected = 21 if mode == 'packing' else 42
    if (
        proof.get('mode') != mode
        or proof.get('status') != 'pass'
        or proof.get('expected_pairs') != expected
        or len(proof.get('pairs', [])) != expected
        or proof.get('all_pairs_bitwise_equal') is not True
        or proof.get('all_new_archives_not_larger') is not True
        or proof.get('study_report_sha256') != runtime.sha(directory / 'report.json')
    ):
        raise ValueError('Need the complete matching lossless archive-pair proof')
    for row in proof['pairs']:
        if (
            row.get('proof_accepted') is not True
            or row.get('process_returncode') != 0
            or row.get('decoded_float32_words_identical') is not True
            or row.get('clock_topology_words_identical') is not True
            or row.get('new_complete_bytes_not_larger') is not True
        ):
            raise ValueError('A lossless pair did not pass with a normal worker exit')
        if mode == 'models' and any(
            row['model'].get(k) is not True
            for k in (
                'canonical_model_words_identical',
                'decoded_predictors_identical',
                'residual_packets_identical',
            )
        ):
            raise ValueError('A model pair changed predictor or correction words')
    layouts = {}
    if mode == 'models':
        for row in proof['pairs']:
            name = (
                row['model']['new_model_metadata'].get('lossless_layout', {}).get('name', 'legacy')
            )
            layouts[name] = layouts.get(name, 0) + 1
    return dict(
        status='pass',
        pairs=expected,
        resources=proof['resources'],
        source_manifest_sha256=runtime.identity(proof['source_sha256_before']),
        proof_sha256=runtime.sha(path),
        actual_new_model_layouts=layouts,
    )


def table(aggregates, *, pilot=False):
    rows = [
        '| Method | Tolerance / D0 | '
        + ('Complete B' if pilot else 'Complete MB')
        + ' | RMS / D0 (%) | max / epsilon | CPU (s) | RSS (MiB) | Pass / attempted |',
        '| --- | --- | --- | --- | --- | --- | --- | --- |',
    ]

    def n(x, d=3):
        return '—' if x is None else f'{x:.{d}f}'

    for a in aggregates:
        size = a['complete_bytes']
        size = str(size) if pilot and size is not None else n(size / 1e6 if size else None)
        rows.append(
            '| '
            + ' | '.join(
                [
                    LABELS[a['method']],
                    f"{100*a['epsilon_ratio']:.2f}%",
                    size,
                    n(a['rms_percent_D0'], 5),
                    n(a['max_over_epsilon']),
                    n(a['total_cpu_seconds'], 2),
                    n(a['max_individual_process_rss_mib'], 1),
                    f"{a['passing_clips']}/{a['attempts']}",
                ]
            )
            + ' |'
        )
    return '\n'.join(rows)


def render_figure(s, dest):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout='constrained')
    axes = axes.ravel()
    colors = ['#58728a', '#087f8c', '#b66a2d']
    for ax, mode in zip(axes, ('packing', 'pilot', 'sperr', 'models')):
        methods = list(dict.fromkeys(a['method'] for a in s['modes'][mode]['aggregates']))
        for i, m in enumerate(methods):
            rows = [
                a
                for a in s['modes'][mode]['aggregates']
                if a['method'] == m and a['comparison_complete']
            ]
            if not rows:
                continue
            x = [a['rms_percent_D0'] if mode == 'sperr' else 100 * a['epsilon_ratio'] for a in rows]
            y = [a['complete_bytes'] / (1000 if mode == 'pilot' else 1e6) for a in rows]
            color = (
                '#087f8c'
                if m in ('native-bitplanes', 'path-rerank', 'sperr-lattice')
                or m.endswith('-bitplanes')
                else '#b66a2d'
                if m == 'native-greedy'
                else '#58728a'
            )
            style = '--' if m.startswith('combined-') else '-'
            ax.plot(x, y, marker='o', linestyle=style, color=color, label=LABELS[m], lw=2, ms=5)
        ax.set_xscale('log')
        ax.grid(True, alpha=0.2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_xlabel(
            'Measured RMS / D0 (%)' if mode == 'sperr' else 'Maximum-error budget / D0 (%)'
        )
        ax.set_ylabel('Complete pilot kB' if mode == 'pilot' else 'Complete field MB')
        ax.legend(frameon=False, fontsize=8, loc='best')
    axes[0].set_title('A  Reversible control packing')
    axes[1].set_title('B  Allocation: 8 tracks × 64 frames')
    axes[2].set_title('C  Shared prediction + SPERR')
    axes[3].set_title('D  Lossless shared-model storage')
    dest.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(dest / f'components.{ext}', dpi=180)
    svg = dest / 'components.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    plt.close(fig)


def render(s, path):
    packing = s['modes']['packing']
    pilot = s['modes']['pilot']
    sperr = s['modes']['sperr']
    p = s['paired']['packing']
    middle = next(x for x in p if x['epsilon_ratio'] == 0.0005)
    allocation = next(x for x in s['paired']['pilot'] if x['epsilon_ratio'] == 0.0005)
    sp = next(x for x in s['paired']['sperr'] if x['epsilon_ratio'] == 0.0005)
    k = pilot['selections']['path-rerank']['profile']
    order = sperr['selections']['sperr-lattice']['profile']
    text = f'''# Borrowed components: same-data measurements

![Storage, allocation and measured rate–distortion](figures/components.png)

Reversible bit-plane packing reduces the native temporal branch by **{middle['reduction_percent']:.2f}%** at the middle maximum-error budget, from **{middle['bytes_before']/1e6:.3f} MB to {middle['bytes_after']/1e6:.3f} MB**. Its spline fit and decoded distortion are unchanged. Across the three error budgets the savings range from **{min(x['reduction_percent'] for x in p):.2f}% to {max(x['reduction_percent'] for x in p):.2f}%**; complete attempted-trial CPU increases are reported rather than hidden.

Lossless packing of shared-model coefficients also improves the strong existing MDZ branches. At the middle bound, the storage-only envelope of historical winners plus new audited candidates decreases from **{s['historical_portfolio']['0.0005']['historical_bytes']/1e6:.3f} MB to {s['historical_portfolio']['0.0005']['expanded_storage_oracle_bytes']/1e6:.3f} MB** (**{s['historical_portfolio']['0.0005']['reduction_percent']:.2f}%**). This is separate from the larger native-branch gain.

The allocation reranker saves **{allocation['reduction_percent']:.2f}%** over ordinary byte DP at the middle budget. This is a small improvement on the frozen eight-track windows, not a full-field compression result. Calibration chose **{k}**. The SPERR residual experiment separately froze **{order}** ordering; its table below retains the measured tradeoff, including losses.

All modes use the same already-seen **3 calibration / 6 evaluation** cloth clips and original coordinate units. Full-field modes retain every vertex and all 240 frames. Allocation uses the frozen 8-track × 64-frame windows, retaining every selected original observation. Exact float64 clocks, original identities and strict coverage apply within each declared scope. The three absolute budgets remain `epsilon = r × D0`, `r ∈ {{0.0001, 0.0005, 0.001}}`, where `D0` is the complete initial-mesh box diagonal. No evaluation result chooses K or ordering. This is incremental development evidence, not an unseen-data claim.

## Full-field reversible packing

Six clips contain **63,673,848 raw geometry bytes**: all 240 frames, exact clocks and one lossless static topology. Packet width is 128 tracks for both native alternatives. Ordinary `auto` and `auto-bitplanes` use the same greedy-mixed polynomial fit, quantization and source-sample audits; only lossless control layout selection changes.

{table(packing['aggregates'])}

At the tightest bound, the new native point is **{packing['aggregates'][3]['complete_bytes']/1e6:.3f} MB / {packing['aggregates'][3]['rms_percent_D0']:.6f}% RMS**, versus the stored direct-MDZ point **{s['historical_direct_mdz']['0.0001']['complete_bytes']/1e6:.3f} MB / {s['historical_direct_mdz']['0.0001']['normalized_rms_percent']:.6f}% RMS** on the same six clips. That sampled pooled point improves both storage and measured RMS. Historical direct-MDZ timing is unavailable here; the table's paired native timings are current measurements.

Every old complete packet remains eligible. `auto-bitplanes` appends signed zigzag + bit transposition, with an optional within-run temporal delta. Fixed 4,096-scalar blocks bound scratch space; only the final bit tail is zero-padded and verified. The inverse exactly restores int32/int64 controls, including signed extrema and checked delta overflow. The descriptor is version 2; original descriptors/archives remain supported. Complete metadata, tail and framing bytes count.

This is an independent implementation inspired by the bit-transposition stage in **PFPL**, not a port of its numerical compressor or its full quantization/difference/zero-elimination pipeline. [Fallin et al., IPDPS 2025](https://doi.org/10.1109/IPDPS64566.2025.00083), [pinned source](https://github.com/burtscher/PFPL/tree/36f5aaef42744ed78b4d1525b03a7fb2168b363c).

## Discrete paths followed by actual packet measurement

The original frozen pilot recipe chooses 8 original tracks and one contiguous 64-frame window per clip. Its pooled raw identity denominator is40,128 B, with clocks/track IDs and no topology. All allocator alternatives retain the common quantized degree0–3 grammar, canonical endpoints, least-squares/admission rules, quantization ratio 0.5, absolute controls and common Zstd level 3 framing.

{table(pilot['aggregates'],pilot=True)}

At the middle bound, **{s['allocation_gain_beyond_seeds']['0.0005']} B** of the **{allocation['bytes_before']-allocation['bytes_after']} B** saved over DP comes from new paths beyond the best of the three existing seed witnesses. The remaining saving comes from retaining the better seed packet in cases where additive DP loses after entropy coding.

For an admitted arc `(a,b)` of degree `d`, the additive cost is `5 + d × dimensions × integer_bytes`. The K-best DAG recurrence retains the K cheapest prefixes at every endpoint. A common suffix adds the same cost regardless of its prefix, so discarding prefixes below rank K cannot remove one of the K best additive paths. Rank 0 matches the ordinary byte-DP witness exactly; this remains a finite quantized catalogue claim.

The reranker first retains unchanged DP, greedy and count-DP packets. It then tries rank replacements one run at a time for at most 2 coordinate passes, comparing complete Zstd packets and independently auditing every unique proposal and the final winner. K is chosen from 1, 4 and 8 on the three calibration windows only. The packet cap is 128; preflight funds `3 + 2 × runs × (K−1)` trials. Budget failures publish no partial winner. All actual counts and duplicate proposals remain in [summary.json](summary.json).

This is **not entropy-global optimization**: compressed bytes couple records, and coordinate search can miss better combinations. K=1 still compares three existing witnesses, so its gain cannot be attributed to new paths. Extra bytes saved beyond the best three seed witnesses are reported separately. The design is first-party; **Mix-Piece** motivates paying attention to interactions between segment records, but its authored segment-grouping algorithm is not implemented here. [Kitsios et al., VLDB Journal 2024](https://doi.org/10.1007/s00778-024-00862-z), [author paper](https://www2.aueb.gr/users/kotidis/Publications/mixpiece.pdf).

## Lattice prediction followed by authored SPERR

The shared-motion numerical code now has neutral ownership in `trajectory_codec.native.motion_model`; the original MDZ wrapper and new SPERR wrapper use it. Lossless float32 seeds and float64 lattice curves are serialized and decoded before forming float32 corrections. Optional Morton order stores one exact permutation and remaps faces back to original vertices. SPERR uses its unchanged pinned `planes-tn` scalar-plane engine with correction tolerance `0.999 × epsilon` and at most that tolerance/sqrt(3) per coordinate. The final original-float32 Euclidean audit remains authoritative after correction rounding and addition.

{table(sperr['aggregates'])}

At the middle budget this composition changes storage by **{sp['reduction_percent']:.2f}%** relative to direct SPERR (positive means fewer bytes); CPU and actual RMS remain separate measurements. Prediction can duplicate work already handled by a wavelet codec or disturb its useful structure. This branch stays explicit, with its calibration-frozen order, rather than being assumed beneficial on every field.

SPERR supplies its authored wavelet, SPECK and outlier/error-bound machinery; our predictor/permutation/framing are separate contributions. [Li, Lindstrom and Clyne, IPDPS 2023](https://doi.org/10.1109/IPDPS54959.2023.00104), [official source](https://github.com/NCAR/SPERR/tree/9a16ab0ea3af8f4d534634a51d51d65acb9fcb37). The historical model wire tag remains readable; it does not attribute first-party fitting to MDZ.

## Packing the shared model without changing its predictor

The same representation idea also applies to float32 seeds and float64 model curves. These are rearranged as IEEE-754 words, with **no new quantization or fitting**. The encoder fits once, retains its complete legacy model packet, and compares complete byte-shuffled and bit-plane packets. The actual winning layout is recorded; the option name `auto-bitplanes` denotes this finite comparison and does not imply that bit planes always win.

{table(s['modes']['models']['aggregates'])}

Model schema 2 has a neutral `shared-motion-model` tag and strictly checked layout descriptors. The decoder derives canonical array shapes/dtypes from the profile, bounds buffers before decompressing, restores every float word and checks normalization/finite-value invariants. Legacy schema 1 remains supported. Since the decoded predictor is unchanged, it produces the same correction samples for the authored MDZ engine. Paired archive audits separately verify exact decoded geometry, model float words, predictor values and residual packet bytes.

The two fixed model branches are lattice + MDZ and Morton + lattice + MDZ, each measured with legacy versus packed model storage on every original case. This is a separate **84-trial** follow-up, recorded under its own source snapshot. It transfers lossless packing to the strong existing branches instead of attributing MDZ's numerical algorithm to this project. MDZ remains [Zhao et al., ICDE 2022](https://doi.org/10.1109/ICDE53745.2022.00007); the fitted predictors and model transport are first-party components.

## Pipeline integration

The generic and native-mesh policies now use `auto-bitplanes` for their existing temporal/grouped candidates; the candidate counts remain 3/5/9 and 3/7/11. The MDZ portfolio uses packed model storage for its optional model/combined members. Explicit `storage_layout='auto'` and `model_storage='legacy'` reproduce the paired controls. Shared model packing, reference corrections and allocation retain separate capability contracts; references and pilot-only optimizers are not promoted into incompatible generic streaming profiles.

Python restores native storage layouts before canonical browser export, so static playback uses the same stored spline controls. Cross-runtime tests cover frames, fractional spline evaluation, clocks, identities and visibility gaps for the new layouts.

## Context and limits

The historical five-family portfolio remains a separate stored measurement. The storage-only envelope below adds current full-field candidates to those audited historical winners; it is not a timed production-selector evaluation. Missing historical search costs are not reconstructed.

| Tolerance / D0 | Historical portfolio MB | Enlarged storage envelope MB | New-component wins /6 |
| --- | --- | --- | --- |
'''
    for q, row in s['historical_portfolio'].items():
        text += f"| {float(q)*100:.2f}% | {row['historical_bytes']/1e6:.3f} | {row['expanded_storage_oracle_bytes']/1e6:.3f} | {row['new_component_wins']}/6 |\n"
    text += '''
One CPU and one numerical thread are used. Each measured trial has a 90 s CPU/wall ceiling. A 384 MiB coordinator plus 768 MiB worker plus 768 MiB optional author child has a conservative 1,920 MiB concurrent address-space ceiling; pilots need no author child. Workspace is 256 MiB for full fields and 64 MiB for allocation. Each mode has a 1,800 s study deadline, 768 MiB disk cap and 272 MiB trial reserve. Measurements use isolated fresh worker processes and a shared heavy-job lock; the on-disk JIT cache was warmed by correctness checks. CPU/wall values charge each complete attempted encode, decode and audit. RSS is the maximum individual-process peak, not a summed concurrent measurement. Unknown resource values stay unknown. Single runs do not provide timing confidence intervals.

Original benchmark files are unchanged. [Compressed raw reports/protocols, frozen source snapshot and hashes](evidence/manifest.json) preserve every trial; native witness archives remain in the external study folders recorded in those reports and can be recomputed. The report builder reads saved JSON only. [Reproduction and usage](../../../cookbook/report.md#evidence) · [Earlier author-codec comparison](../../../cookbook/report.md#evidence).

For an external agent, start with [the compact decision summary](agent-summary.json); load the full tables or raw trials only when a claim needs checking.
'''
    path.write_text(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for m in study.MODES:
        p.add_argument(
            '--' + m, type=Path, required=True, help='Completed external study directory'
        )
    p.add_argument('--packing-audit', type=Path, required=True)
    p.add_argument('--model-audit', type=Path, required=True)
    p.add_argument(
        '--history', type=Path, default=ROOT / 'docs/demos/cloth/morton-lattice/summary.json'
    )
    p.add_argument('--output', type=Path, default=ROOT / 'docs/demos/cloth/components')
    a = p.parse_args()
    dirs = {m: getattr(a, m).resolve() for m in study.MODES}
    reports = {m: read(d / 'report.json') for m, d in dirs.items()}
    s = summary(reports, read(a.history))
    proofs = {
        mode: paired_proof(path, mode, dirs[mode])
        for mode, path in [('packing', a.packing_audit), ('models', a.model_audit)]
    }
    a.output.mkdir(parents=True, exist_ok=True)
    inputs = archive_inputs(dirs, a.output / 'evidence')
    s['input_files'] = inputs
    s['historical_summary_sha256'] = runtime.sha(a.history)
    for mode, path in [('packing', a.packing_audit), ('models', a.model_audit)]:
        target = a.output / 'evidence' / f'{mode}-pairs.json.gz'
        target.write_bytes(gzip.compress(path.read_bytes(), mtime=0))
        inputs[mode + '-pairs'] = dict(
            path=target.name,
            uncompressed_sha256=runtime.sha(path),
            stored_sha256=runtime.sha(target),
        )
    runtime.dump(a.output / 'evidence/manifest.json', dict(schema=1, files=inputs))
    s['lossless_pair_audits'] = proofs
    s['builder_sha256'] = runtime.sha(Path(__file__))
    runtime.dump(a.output / 'summary.json', s)
    agent = dict(
        schema=1,
        scope='same already-seen3calibration/6evaluation cloth clips; original error budgets and strict full observation coverage',
        trials=sum(x['measured_trials'] for x in s['modes'].values()),
        failed_trials=sum(len(x['failed_trials']) for x in s['modes'].values()),
        choices=dict(
            native_layout='auto-bitplanes',
            native_legacy_layout='auto',
            model_storage='auto-bitplanes',
            model_legacy_storage='legacy',
            pilot_k_paths=int(s['modes']['pilot']['selections']['path-rerank']['profile'][1:]),
            sperr_order=s['modes']['sperr']['selections']['sperr-lattice']['profile'],
        ),
        paired=s['paired'],
        storage_envelope={
            k: {
                n: v[n]
                for n in (
                    'historical_bytes',
                    'expanded_storage_oracle_bytes',
                    'reduction_percent',
                    'new_component_wins',
                )
            }
            for k, v in s['historical_portfolio'].items()
        },
        resource_budget=dict(
            one_cpu=True,
            concurrent_address_space_bytes=1920 << 20,
            trial_cpu_wall_seconds=90,
            full_field_work_bytes=256 << 20,
            pilot_work_bytes=64 << 20,
        ),
        lossless_pairs={k: v['pairs'] for k, v in s['lossless_pair_audits'].items()},
        caveats=[
            'Pilot allocation is8tracks x64frames, not a full-field rate.',
            'Storage envelope combines audited historical winners and new candidates; historical total search CPU is unavailable.',
            'Choices and CPU/storage changes describe this corpus; new fields require measured pilots.',
        ],
        details='summary.json',
        report='README.md',
        evidence='evidence/manifest.json',
    )
    runtime.dump(a.output / 'agent-summary.json', agent)
    render_figure(s, a.output / 'figures')
    render(s, a.output / 'README.md')
    print(
        json.dumps(
            dict(
                status='complete',
                summary=str(a.output / 'summary.json'),
                modes={m: x['measured_trials'] for m, x in s['modes'].items()},
            )
        )
    )


if __name__ == '__main__':
    main()

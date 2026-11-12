"""Inventory local trajectory containers and estimate storage from bounded pilots.

Only numeric coordinate/visibility arrays are loaded. ZIP member headers identify
image/depth overhead without decoding it. Estimates are not whole-corpus archives
or statistical confidence intervals. No third-party source arrays are exported.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
import zipfile


class NotTrajectoryField(ValueError):
    pass


def archive_framing_bytes(shape, dtype, batch_tracks=128):
    """Exact TRCSTREAM1 framing for one field, excluding its native packets."""
    from trajectory_codec.cli import ARCHIVE_MAGIC, U64

    if (
        not isinstance(batch_tracks, int)
        or batch_tracks < 1
        or len(shape) != 3
        or any(not isinstance(n, int) or n < 1 for n in shape)
    ):
        raise ValueError('expected positive field shape and batch size')
    identity = json.dumps(
        dict(version=1, shape=list(shape), dtype=dtype, batch_tracks=batch_tracks),
        separators=(',', ':'),
    ).encode()
    return (
        len(ARCHIVE_MAGIC)
        + U64.size
        + len(identity)
        + U64.size * ((shape[0] + batch_tracks - 1) // batch_tracks)
    )


def array_header(stream):
    """Read at most NumPy's standard bounded header, never an array/pickle body."""
    import numpy as np
    from numpy.lib import format

    version = format.read_magic(stream)
    shape, fortran, dtype = format._read_array_header(stream, version, max_header_size=16384)
    count = math.prod(shape)
    if count < 0 or any(n < 0 for n in shape):
        raise ValueError('negative array shape')
    return dict(
        shape=list(shape),
        dtype=dtype.str,
        object_dtype=bool(dtype.hasobject),
        fortran_order=bool(fortran),
        raw_array_bytes=count * dtype.itemsize,
    )


def inspect_source(path, dataset):
    """Header-only record; do not interpret compressed image or object bodies."""
    path = Path(path)
    stat = path.stat()
    record = dict(
        filename=path.name, source_container_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns
    )
    if dataset == 'kubric':
        with path.open('rb') as f:
            head = array_header(f)
        if head['object_dtype'] or len(head['shape']) != 3 or head['shape'][-1] != 3:
            raise ValueError(f'unsupported Kubric channels in {path.name}')
        n, t, _ = head['shape']
        itemsize = head['raw_array_bytes'] // max(1, n * t * 3)
        record.update(
            shape=[n, t, 2],
            dtype=head['dtype'],
            coordinates_bytes=n * t * 2 * itemsize,
            coordinate_zip_bytes=None,
            visibility_array_bytes=n * t,
            stored_visibility_channel_bytes=n * t * itemsize,
            ancillary_members={},
        )
    else:
        members = {}
        with zipfile.ZipFile(path) as archive:
            if not {'tracks_XYZ.npy', 'visibility.npy'} <= set(archive.namelist()):
                raise NotTrajectoryField(f'{path.name} has no tracks_XYZ/visibility pair')
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if not info.filename.endswith('.npy'):
                    raise ValueError(f'non-NPY member in {path.name}')
                try:
                    with archive.open(info) as stream:
                        head = array_header(stream)
                except Exception as exc:
                    if info.filename in ('tracks_XYZ.npy', 'visibility.npy'):
                        raise ValueError(
                            f'unreadable required numeric header {path.name}/{info.filename}: {exc}'
                        ) from exc
                    # Broken bundled multimedia is not a reason to decode it or
                    # discard a readable trajectory field. Keep exact ZIP bytes.
                    head = dict(
                        shape=None,
                        dtype=None,
                        object_dtype=None,
                        fortran_order=None,
                        raw_array_bytes=0,
                        header_failure=dict(type=type(exc).__name__, message=str(exc)[:200]),
                    )
                members[info.filename[:-4]] = dict(
                    head,
                    zip_member_bytes=info.compress_size,
                    npy_member_bytes=info.file_size,
                    crc32=info.CRC,
                )
        coord, visible = members.pop('tracks_XYZ'), members.pop('visibility')
        if (
            coord['object_dtype']
            or visible['object_dtype']
            or len(coord['shape']) != 3
            or coord['shape'][-1] != 3
            or visible['shape'] != coord['shape'][:2]
        ):
            raise ValueError(f'unsupported coordinate/visibility header in {path.name}')
        t, n, d = coord['shape']
        record.update(
            shape=[n, t, d],
            dtype=coord['dtype'],
            coordinates_bytes=coord['raw_array_bytes'],
            coordinate_zip_bytes=coord['zip_member_bytes'],
            visibility_array_bytes=visible['raw_array_bytes'],
            visibility_zip_bytes=visible['zip_member_bytes'],
            coordinates_crc32=coord['crc32'],
            visibility_crc32=visible['crc32'],
            ancillary_members=members,
        )
    record['dense_positions'] = record['shape'][0] * record['shape'][1]
    record['float32_coordinates_bytes'] = record['dense_positions'] * record['shape'][2] * 4
    record['frame_index_times_bytes_per_file'] = record['shape'][1] * 8
    return record


def inventory(roots, cached=None):
    result = {}
    for dataset, root in roots.items():
        root = Path(root)
        suffix = '*.npy' if dataset == 'kubric' else '*.npz'
        direct = sorted(root.glob(suffix))
        nested = sorted(p for p in root.rglob(suffix) if p.parent != root)
        paths = direct + nested
        if not paths:
            raise ValueError(f'no direct source files for {dataset}: {root}')
        cached_files = {r['filename']: r for r in (cached or {}).get(dataset, {}).get('files', [])}
        records = []
        failures = []
        excluded = []
        duplicates = []
        seen_names = {}
        for path in paths:
            try:
                relative = str(path.relative_to(root))
                previous = cached_files.get(relative)
                stat = path.stat()
                if (
                    previous
                    and previous['source_container_bytes'] == stat.st_size
                    and previous['mtime_ns'] == stat.st_mtime_ns
                ):
                    record = previous.copy()
                else:
                    record = inspect_source(path, dataset)
                record['filename'] = relative
                record['stratum'] = 'direct' if path.parent == root else 'nested-only'
                old = seen_names.get(path.name)
                # A tmp copy may omit JPEGs but preserve the same named numeric
                # field. CRC/header agreement is recorded, never described as a
                # fresh cryptographic equality proof or a cross-view merge.
                keys = (
                    'shape',
                    'dtype',
                    'coordinates_crc32',
                    'visibility_crc32',
                    'coordinates_bytes',
                    'visibility_array_bytes',
                )
                if (
                    old is not None
                    and dataset != 'kubric'
                    and all(old.get(k) == record.get(k) for k in keys)
                ):
                    duplicates.append(
                        dict(
                            filename=relative,
                            alias_of=old['filename'],
                            source_container_bytes=stat.st_size,
                            basis='same basename; coordinate+visibility ZIP CRC32, shapes, dtypes and byte counts match',
                        )
                    )
                    continue
                records.append(record)
                seen_names[path.name] = record
            except NotTrajectoryField as exc:
                excluded.append(
                    dict(
                        filename=str(path.relative_to(root)),
                        source_container_bytes=path.stat().st_size,
                        reason=str(exc),
                    )
                )
            except Exception as exc:
                failures.append(
                    dict(
                        filename=str(path.relative_to(root)),
                        source_container_bytes=path.stat().st_size,
                        failure=dict(type=type(exc).__name__, message=str(exc)[:400]),
                    )
                )
                print('HEADER_FAILURE', dataset, path.name, str(exc)[:200], flush=True)
        ancillary = {}
        for record in records:
            for key, member in record['ancillary_members'].items():
                dest = ancillary.setdefault(
                    key,
                    dict(
                        files=0,
                        zip_member_bytes=0,
                        raw_array_bytes=0,
                        npy_member_bytes=0,
                        header_failures=0,
                    ),
                )
                dest['files'] += 1
                dest['header_failures'] += int('header_failure' in member)
                for k in ('zip_member_bytes', 'raw_array_bytes', 'npy_member_bytes'):
                    dest[k] += member[k]
        counts = Counter((tuple(r['shape']), r['dtype']) for r in records)
        summary = dict(
            root=str(root.resolve()),
            direct_source_files=len(direct),
            all_container_files=len(paths),
            unique_trajectory_fields=len(records),
            numeric_alias_files=len(duplicates),
            non_trajectory_files_excluded=len(excluded),
            readable_coordinate_header_files=len(records),
            unreadable_coordinate_header_files=len(failures),
            nested_source_files=len(nested),
            numeric_alias_bytes=sum(r['source_container_bytes'] for r in duplicates),
            source_container_bytes=sum(p.stat().st_size for p in paths),
            canonical_source_container_bytes=sum(r['source_container_bytes'] for r in records),
            coordinates_bytes=sum(r['coordinates_bytes'] for r in records),
            float32_coordinates_bytes=sum(r['float32_coordinates_bytes'] for r in records),
            visibility_array_bytes=sum(r['visibility_array_bytes'] for r in records),
            frame_index_times_bytes=sum(r['frame_index_times_bytes_per_file'] for r in records),
            archive_framing_bytes=sum(
                archive_framing_bytes(r['shape'], r['dtype']) for r in records
            ),
            archive_packets=sum((r['shape'][0] + 127) // 128 for r in records),
            tracks=sum(r['shape'][0] for r in records),
            dense_positions=sum(r['dense_positions'] for r in records),
            shape_dtype_counts=[
                dict(shape=list(shape), dtype=dtype, files=count)
                for (shape, dtype), count in sorted(counts.items())
            ],
            ancillary_members=ancillary,
            inventory_identity_sha256=hashlib.sha256(
                json.dumps(records, sort_keys=True).encode()
            ).hexdigest(),
        )
        summary['strata'] = {
            kind: dict(
                source_files=sum(r['stratum'] == kind for r in records),
                coordinates_bytes=sum(
                    r['coordinates_bytes'] for r in records if r['stratum'] == kind
                ),
                archive_framing_bytes=sum(
                    archive_framing_bytes(r['shape'], r['dtype'])
                    for r in records
                    if r['stratum'] == kind
                ),
            )
            for kind in sorted({r['stratum'] for r in records})
        }
        result[dataset] = dict(
            summary=summary,
            files=records,
            unreadable_sources=failures,
            numeric_aliases=duplicates,
            non_trajectory_files=excluded,
        )
        print(
            'INVENTORY',
            dataset,
            summary['unique_trajectory_fields'],
            summary['coordinates_bytes'],
            flush=True,
        )
    return result


def select_files(records, dataset, count):
    """Even filename-hash ranks; independent of content/compressibility."""
    records = sorted(
        records, key=lambda r: hashlib.sha256(f'{dataset}/{r["filename"]}'.encode()).digest()
    )
    count = min(count, len(records))
    if count < 1:
        return []
    ranks = (
        [len(records) // 2]
        if count == 1
        else [i * (len(records) - 1) // (count - 1) for i in range(count)]
    )
    return [records[i] for i in ranks]


def stratified_files(records, dataset, count):
    kinds = sorted({r.get('stratum', 'direct') for r in records})
    if len(kinds) == 1:
        return select_files(records, dataset, count)
    if count < len(kinds):
        raise ValueError('file budget cannot cover both direct and additional nested source strata')
    groups = {kind: [r for r in records if r.get('stratum', 'direct') == kind] for kind in kinds}
    direct_count = min(len(groups.get('direct', [])), max(1, count // 4))
    nested_count = min(len(groups.get('nested-only', [])), count - direct_count)
    direct_count = min(len(groups.get('direct', [])), count - nested_count)
    return select_files(groups.get('direct', []), dataset, direct_count) + select_files(
        groups.get('nested-only', []), dataset, nested_count
    )


def numeric_field(path, dataset):
    import numpy as np

    if dataset == 'kubric':
        raw = np.load(path, allow_pickle=False, mmap_mode='r')
        X, valid = raw[..., :2], np.asarray(raw[..., 2], dtype=bool)
        if not np.all((raw[..., 2] == 0) | (raw[..., 2] == 1)):
            raise ValueError('nonbinary Kubric visibility')
    else:
        with np.load(path, allow_pickle=False) as archive:
            X = archive['tracks_XYZ'].transpose(1, 0, 2)
            visible = archive['visibility']
        if not np.all((visible == 0) | (visible == 1)):
            raise ValueError('nonbinary TAPVid visibility')
        valid = visible.T.astype(bool, copy=False)
    return X, valid


def estimate_dataset(summary, rows):
    """Scale complete-packet bytes by dense source-coordinate bytes per stratum."""
    if len(summary.get('strata', {})) > 1:
        strata = {
            kind: estimate_dataset(
                dict(
                    coordinates_bytes=s['coordinates_bytes'],
                    direct_source_files=s['source_files'],
                    archive_framing_bytes=s.get('archive_framing_bytes', 0),
                ),
                [r for r in rows if r.get('stratum', 'direct') == kind],
            )
            for kind, s in summary['strata'].items()
        }
        available = [r for r in strata.values() if r['status'] != 'unavailable']
        return dict(
            status='pilot-extrapolation' if len(available) == len(strata) else 'incomplete-strata',
            strata=strata,
            sampled_files=sum(r.get('sampled_files', 0) for r in available),
            estimated_packet_bytes=sum(r['estimated_packet_bytes'] for r in available),
            archive_framing_bytes=sum(r['archive_framing_bytes'] for r in available),
            estimated_archive_bytes=sum(r['estimated_archive_bytes'] for r in available),
            observed_ratio_envelope_packet_bytes=[
                sum(r['observed_ratio_envelope_packet_bytes'][i] for r in available) for i in (0, 1)
            ],
            observed_ratio_envelope_archive_bytes=[
                sum(r['observed_ratio_envelope_archive_bytes'][i] for r in available)
                for i in (0, 1)
            ],
            envelope_is_confidence_interval=False,
            selected_methods=dict(Counter(r['method'] for r in rows if r['status'] == 'selected')),
        )
    good = [r for r in rows if r['status'] == 'selected']
    if not good:
        return dict(status='unavailable', failures=len(rows))
    denominator = sum(r['pilot_coordinates_bytes'] for r in good)
    ratios = [r['selected_packet_bytes'] / r['pilot_coordinates_bytes'] for r in good]
    factor = summary['coordinates_bytes']
    point = round(factor * sum(r['selected_packet_bytes'] for r in good) / denominator)
    envelope = [round(factor * min(ratios)), round(factor * max(ratios))]
    framing = summary.get('archive_framing_bytes', 0)
    return dict(
        status='pilot-extrapolation',
        sampled_files=len(good),
        source_files=summary.get('unique_trajectory_fields', summary['direct_source_files']),
        failed_files=len(rows) - len(good),
        sampled_tracks=sum(r['sampled_tracks'] for r in good),
        sampled_dense_positions=sum(r['sampled_dense_positions'] for r in good),
        sampled_visible_positions=sum(r['sampled_visible_positions'] for r in good),
        pilot_packet_bytes=sum(r['selected_packet_bytes'] for r in good),
        pilot_coordinates_bytes=denominator,
        weighted_packet_to_coordinates_ratio=sum(r['selected_packet_bytes'] for r in good)
        / denominator,
        estimated_packet_bytes=point,
        archive_framing_bytes=framing,
        estimated_archive_bytes=point + framing,
        observed_ratio_envelope_packet_bytes=envelope,
        observed_ratio_envelope_archive_bytes=[n + framing for n in envelope],
        envelope_is_confidence_interval=False,
        selected_methods=dict(Counter(r['method'] for r in good)),
    )


def write_report(report, destination):
    def size(n):
        return f'{n/1e9:.3f} GB ({n/(1<<30):.3f} GiB)'

    rows = []
    for name, data in report['datasets'].items():
        s = data['summary']
        e = report.get('estimates', {}).get(name, {})
        value = (
            size(e['estimated_archive_bytes']) if 'estimated_archive_bytes' in e else 'not measured'
        )
        envelope = (
            '–'.join(f'{n/1e9:.3f}' for n in e.get('observed_ratio_envelope_archive_bytes', []))
            or '—'
        )
        rows.append(
            f'<tr><td>{html.escape(name)}</td><td>{s["unique_trajectory_fields"]:,}</td><td>{s["tracks"]:,}</td><td>{s["dense_positions"]:,}</td><td>{size(s["source_container_bytes"])}</td><td>{size(s["coordinates_bytes"])}</td><td>{value}</td><td>{envelope} GB</td></tr>'
        )
    estimates = report.get('estimates', {})
    total = sum(e.get('estimated_archive_bytes', 0) for e in estimates.values())
    low = sum(e.get('observed_ratio_envelope_archive_bytes', [0, 0])[0] for e in estimates.values())
    high = sum(
        e.get('observed_ratio_envelope_archive_bytes', [0, 0])[1] for e in estimates.values()
    )
    framing = sum(e.get('archive_framing_bytes', 0) for e in estimates.values())
    packets = sum(e.get('estimated_packet_bytes', 0) for e in estimates.values())
    headline = (
        f'Estimated trajectory archives: {size(total)}'
        if estimates
        else 'Exact inventory; pilots pending'
    )
    json_name = Path(destination).with_suffix('.json').name
    # The caller saves the JSON with a stable inventory basename.
    json_name = 'trajectory-storage-inventory.json'
    body = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>How much storage for the local trajectory corpus?</title><style>body{{font:16px/1.6 system-ui;margin:0;background:#f5f7fb;color:#182338}}main{{max-width:1250px;margin:40px auto;padding:28px;background:white;border-radius:16px}}h1{{font-size:2rem;line-height:1.2}}.hero{{background:#e9f3ff;padding:20px;border-radius:10px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:12px 9px;border-bottom:1px solid #dce3ef;text-align:right}}th:first-child,td:first-child{{text-align:left}}.scroll{{overflow:auto}}code{{background:#f1f4f8;padding:2px 5px}}a{{color:#1656ad}}small{{color:#526277}}</style><main><h1>How much storage for the local trajectory corpus?</h1><p class="hero"><b>{headline}</b><br>Observed pilot-ratio envelope: {size(low)}–{size(high)}. This is an extrapolation, not an all-corpus encoded archive or a statistical confidence interval.</p><p>Strict coverage; no tracks are dropped. Maximum Euclidean error is <b>0.5 pixels for Kubric</b> and <b>0.01 meters for TAPVid3D</b>, checked at every original visible pilot sample after restoring the original float32 or float64 dtype. Source frame-index timestamps, gaps and identities are retained.</p><div class="scroll"><table><thead><tr><th>Dataset</th><th>Source files</th><th>Tracks</th><th>Dense positions</th><th>Original containers</th><th>Raw coordinate arrays</th><th>Estimated archives</th><th>Observed ratio envelope</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div><h2>What is counted?</h2><p>The inventory reads array headers from direct and nested numeric source files in the four configured roots. Named tmp copies with matching coordinate/visibility ZIP CRC32, shapes, dtypes and byte counts are represented once, preferring the direct copy. This is header/CRC matching, not a fresh cryptographic payload-equality proof. Additional tmp-only fields are included. Prepared benchmark copies and non-trajectory point-cloud assets are excluded. All distinct source files are counted, including their camera-coordinate representations; no claim is made that physical tracks across camera views are unique. The total is the available local corpus identified by these roots, not every trajectory dataset on the internet.</p><p>Raw coordinates count all dense coordinate slots, including invisible slots. Original container bytes also contain visibility, query seeds, calibration, JPEGs and sometimes depth predictions. Those images and depths are not trajectory codec inputs and are <b>not replaced by the estimated trajectory packets</b>. If the original multimedia must be retained, its storage stays separate.</p><h2>How the estimate is made</h2><p>Up to eight files per dataset are selected at equally spaced ranks after hashing dataset/relative-filename, without content filtering. Where a dataset has both direct and additional nested fields, two direct and six nested files are requested and extrapolated as separate source strata. Each contributes one center tile of up to 128 tracks, with all frames; a 65,536-position ceiling can reduce the count. Each uses the same finite five-candidate balanced profile: dense delta, temporal sparse, grouped sparse, affine shared motion and rigid groups. The smallest complete passing packet wins. Every measured packet is freshly decoded and audited; all headers, permutations, models and masks count.</p><p>Within each source stratum, the point estimate is its exact dense source-coordinate bytes multiplied by the pooled ratio of winning pilot packet bytes to pilot coordinate bytes. Stratum estimates are summed. The low/high envelope instead uses each stratum's smallest/largest observed file ratio, then sums those ranges. The range captures observed heterogeneity only and may miss other fields or unfavorable packet boundaries. It is not a confidence interval. These pilots select and measure on the same tiles; the full field has not been encoded or audited. Per-file winners can change beyond the pilot.</p><p>Packet width is 128 tracks, matching the intended stream batch width. Native packet storage is estimated at {size(packets)}. Exact TRCSTREAM1 framing for every unique field at batch width 128 adds {framing:,} bytes: the magic, compact shape/dtype/version identity, 8-byte identity length, and one 8-byte packet length per batch. The headline includes this framing. Source filename/alias manifests, external indexes, redundancy, backups, report files and .tview display exports are not included. Coordinate units are never pooled into one error average.</p><h2>Resource and source identity</h2><p>One pinned CPU, one BLAS/Numba thread, a 2 GiB address-space ceiling, 256 MiB packet workspace, and 300 CPU / 360 wall seconds. Image/depth payloads and object arrays are never decoded. A malformed bundled multimedia header is recorded separately; required numeric headers must be readable. Header inspection does not validate every full numeric payload CRC. Source hashes identify the encoder code, numeric pilot snapshot and header inventory; whole multimedia source files are not hashed. Peak RSS: {report.get('process_peak_rss_bytes',0)/(1<<20):.1f} MiB. Total elapsed time: {report.get('elapsed_seconds',0):.1f} seconds.</p><p><a href="{json_name}">Machine-readable inventory, pilots, failures and provenance</a></p><small>Generated locally on 2026-11-01. Units: GB = 10⁹ bytes; GiB = 2³⁰ bytes. No third-party source arrays are included in this report.</small></main></html>'''
    Path(destination).write_text(body)


def run(args):
    from benchmarks.trajectory.datasets import DEFAULT_ROOTS
    from trajectory_agent.selection import select_encoder, _source_fingerprints

    roots = DEFAULT_ROOTS.copy()
    for name in roots:
        if getattr(args, name + '_root') is not None:
            roots[name] = getattr(args, name + '_root')
    report = dict(
        schema=1,
        status='running',
        date='2026-11-01',
        scope='Unique named numeric trajectory fields from four configured local roots, including additional tmp-only fields; no images/depth payloads decoded.',
        dataset_file_selection='Ascending SHA256(dataset/filename), equally spaced inclusive ranks; content-independent.',
        dtype_policy='Preserve original source coordinate dtype; no float32 reference conversion.',
        coverage='strict, all original visible pilot samples',
        tolerance={
            'kubric': dict(epsilon=0.5, units='pixels'),
            **{n: dict(epsilon=0.01, units='meters') for n in roots if n != 'kubric'},
        },
        resource_controls=dict(
            affinity=sorted(os.sched_getaffinity(0)),
            threads=1,
            hard_address_space_bytes=2 << 30,
            cpu_seconds=300,
            wall_seconds=360,
            packet_workspace_bytes=256 << 20,
        ),
        datasets={},
        pilots=[],
        estimates={},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    def save():
        report['elapsed_seconds'] = time.perf_counter() - started
        report['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        write_report(report, args.report)

    cached = (
        json.loads(args.reuse_inventory.read_text()).get('datasets', {})
        if args.reuse_inventory
        else None
    )
    report['datasets'] = inventory(roots, cached)
    report['inventory_cache_reused'] = str(args.reuse_inventory) if args.reuse_inventory else None
    report['benchmark_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save()
    if args.inventory_only:
        report['status'] = 'inventory-only'
        save()
        return
    # Freeze source identity before candidate JIT/native warmup and measurements.
    code = _source_fingerprints()
    report['code_sha256'] = code
    for dataset, data in report['datasets'].items():
        for record in stratified_files(data['files'], dataset, args.files_per_dataset):
            path = Path(roots[dataset]) / record['filename']
            row = dict(
                dataset=dataset,
                filename=record['filename'],
                stratum=record['stratum'],
                source_dtype=record['dtype'],
                source_shape=record['shape'],
                status='running',
                epsilon=report['tolerance'][dataset]['epsilon'],
            )
            report['pilots'].append(row)
            save()
            try:
                if record['coordinates_bytes'] + record['visibility_array_bytes'] > 128 << 20:
                    raise MemoryError(
                        'numeric source field exceeds the 128 MiB load preflight limit'
                    )
                X, valid = numeric_field(path, dataset)
                if list(X.shape) != record['shape'] or X.dtype.str != record['dtype']:
                    raise ValueError('source numeric header changed during inventory')
                plan = select_encoder(
                    X,
                    valid=valid,
                    epsilon=row['epsilon'],
                    profile='balanced',
                    pilot_tracks=128,
                    tile_tracks=128,
                    max_pilot_samples=65536,
                    max_work_bytes=256 << 20,
                    threads=1,
                    data_id=dict(
                        dataset=dataset,
                        filename=path.name,
                        header_inventory_identity=data['summary']['inventory_identity_sha256'],
                    ),
                )
                selected = plan['selected']
                s = plan['summary']
                row.update(
                    status='selected',
                    method=selected['method'],
                    options=selected['options'],
                    selected_packet_bytes=selected['complete_packet_bytes'],
                    sampled_tracks=s['sampled_tracks'],
                    sampled_dense_positions=s['sampled_positions'],
                    sampled_visible_positions=s['visible_samples'],
                    pilot_coordinates_bytes=s['sampled_positions'] * X.shape[2] * X.dtype.itemsize,
                    plan=plan,
                )
            except Exception as exc:
                if isinstance(exc, TimeoutError):
                    raise
                row.update(
                    status='failed', failure=dict(type=type(exc).__name__, message=str(exc)[:400])
                )
                if hasattr(exc, 'plan'):
                    row['plan'] = exc.plan
            report['estimates'][dataset] = estimate_dataset(
                data['summary'], [r for r in report['pilots'] if r['dataset'] == dataset]
            )
            save()
            print(
                'PILOT',
                dataset,
                path.name,
                row['status'],
                row.get('method'),
                row.get('selected_packet_bytes'),
                flush=True,
            )
    end = _source_fingerprints()
    report['code_unchanged'] = end == code
    report['benchmark_unchanged'] = (
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == report['benchmark_sha256']
    )
    if not report['code_unchanged']:
        raise ValueError('encoder code changed during study')
    report['status'] = 'complete'
    save()
    print('COMPLETE', report['elapsed_seconds'], report['process_peak_rss_bytes'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    p.add_argument('--files-per-dataset', type=int, default=8)
    p.add_argument('--inventory-only', action='store_true')
    p.add_argument('--cpu', type=int, default=None)
    p.add_argument(
        '--reuse-inventory',
        type=Path,
        help='reuse header records only when current file size and mtime still match',
    )
    for name in ('kubric', 'adt', 'pstudio', 'drivetrack'):
        p.add_argument('--' + name + '-root', type=Path)
    args = p.parse_args()
    if not 1 <= args.files_per_dataset <= 8:
        p.error('files-per-dataset must be in [1,8]')
    for key in (
        'OPENBLAS_NUM_THREADS',
        'MKL_NUM_THREADS',
        'OMP_NUM_THREADS',
        'BLIS_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
        'NUMBA_NUM_THREADS',
    ):
        os.environ[key] = '1'
    allowed = sorted(os.sched_getaffinity(0))
    cpu = allowed[0] if args.cpu is None else args.cpu
    if cpu not in allowed:
        p.error('requested CPU is not allowed')
    os.sched_setaffinity(0, {cpu})
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (300, 305))

    def timeout(signum, frame):
        raise TimeoutError('360-second whole-study wall limit reached')

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(360)
    run(args)


if __name__ == '__main__':
    main()

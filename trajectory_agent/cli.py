"""Bounded inspect → measure → choose → stream → verify workflow.

Only standard-library modules are imported until process limits are installed.
The planner runs locally; no external model or service is required.
"""

from __future__ import annotations
import argparse, hashlib, html, json, math, os, signal, sys, tempfile, time
from pathlib import Path


def parser():
    from trajectory_common.capabilities import SCOPES, MATURITIES

    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser(
        'capabilities', help='Discover static codec contracts without numerical imports'
    )
    c.add_argument('--scope', choices=SCOPES)
    c.add_argument('--maturity', choices=MATURITIES)
    c.add_argument('--describe', metavar='ID', help='Describe one scoped encoder/profile ID')
    c.add_argument('--dimensions', type=int, choices=(2, 3))
    c.add_argument('--dtype', choices=('float32', 'float64'))
    c.add_argument('--visibility', choices=('complete', 'gaps'))
    c.add_argument('--topology', choices=('none', 'fixed-triangles', 'changing'))
    for name in ('inspect', 'select', 'compress'):
        s = sub.add_parser(name)
        s.add_argument('input', type=Path)
        s.add_argument('--times', type=Path)
        s.add_argument('--valid', type=Path)
        s.add_argument('--output-dir', type=Path)
        s.add_argument('--pilot-tracks', type=int, default=256)
        s.add_argument('--tile-tracks', type=int, default=128)
        s.add_argument('--max-pilot-samples', type=int, default=65536)
        s.add_argument('--threads', type=int, choices=range(1, 9), default=1)
        s.add_argument('--memory-mib', type=int, default=2048)
        s.add_argument('--work-mib', type=int, default=256)
        s.add_argument('--cpu-seconds', type=int, default=600)
        s.add_argument('--wall-seconds', type=float, default=600.0)
        if name != 'inspect':
            s.add_argument(
                '--epsilon',
                type=float,
                required=True,
                help='Euclidean error bound in source coordinate units',
            )
            s.add_argument(
                '--profile', choices=('quick', 'balanced', 'thorough'), default='balanced'
            )
            s.add_argument(
                '--drop-fraction',
                type=float,
                default=0.0,
                help='explicit maximum nonempty-track removal per packet, default0',
            )
            s.add_argument('--batch-tracks', type=int, default=128)
            s.add_argument(
                '--search-cache-mib',
                type=int,
                default=None,
                help='Pilot packet-cache cap within workspace; 0 disables reuse',
            )
            s.add_argument(
                '--search-max-nodes',
                type=int,
                default=256,
                help='Maximum detailed pilot search nodes; aggregate counts remain exact',
            )
            s.add_argument(
                '--search-max-leaf-trials',
                type=int,
                default=None,
                help='Pilot executed codec-API leaf allowance; excludes backend model/layout subtrials',
            )
        if name == 'compress':
            s.add_argument('-o', '--output', type=Path, required=True)
    return p


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def _file_id(path):
    stat = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    if (stat.st_ino, stat.st_size, stat.st_mtime_ns) != (
        path.stat().st_ino,
        path.stat().st_size,
        path.stat().st_mtime_ns,
    ):
        raise ValueError('Input changed while fingerprinting: ' + str(path))
    return dict(
        path=str(path.resolve()),
        sha256=h.hexdigest(),
        bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        inode=stat.st_ino,
    )


def _unchanged(ids):
    for item in ids.values():
        stat = Path(item['path']).stat()
        if (stat.st_ino, stat.st_size, stat.st_mtime_ns) != (
            item['inode'],
            item['bytes'],
            item['mtime_ns'],
        ):
            raise ValueError('Input changed during the run: ' + item['path'])


def _header(path):
    from trajectory_codec.cli import NpyReader

    reader = NpyReader(path)
    try:
        return dict(shape=reader.shape, dtype=reader.dtype, offset=reader.handle.tell())
    finally:
        reader.close()


def _read_rows(path, header, first, count):
    import numpy as np

    per = math.prod(header['shape'][1:])
    dtype = header['dtype']
    with path.open('rb') as f:
        f.seek(header['offset'] + first * per * dtype.itemsize)
        result = np.fromfile(f, dtype=dtype, count=count * per)
    if result.size != count * per:
        raise ValueError('Input truncated during pilot loading')
    return result.reshape(count, *header['shape'][1:])


def _source(args):
    import numpy as np
    from trajectory_codec import api

    ids = {
        name: _file_id(path)
        for name, path in (('positions', args.input), ('times', args.times), ('valid', args.valid))
        if path is not None
    }
    h = _header(args.input)
    M, T, D = api._shape(list(h['shape']))
    if h['dtype'] not in (np.dtype('float32'), np.dtype('float64')) or T > 4096:
        raise ValueError('Use float32/float64 (tracks,frames,2or3), at most4096frames per track')
    v = _header(args.valid) if args.valid else None
    if v and (v['shape'] != (M, T) or v['dtype'] != np.dtype('bool')):
        raise ValueError('Validity must be boolean (tracks,frames)')
    th = _header(args.times) if args.times else None
    if th and (th['shape'] != (T,) or th['dtype'] != np.dtype('float64')):
        raise ValueError('Times must be a float64 vector')
    times = _read_rows(args.times, th, 0, T).reshape(T) if th else np.arange(T, dtype=np.float64)
    if not np.all(np.isfinite(times)) or not np.all(times[1:] > times[:-1]):
        raise ValueError('Times must be finite and strictly increasing')
    from .selection import track_tiles

    ranges = track_tiles(
        h['shape'],
        pilot_tracks=args.pilot_tracks,
        tile_tracks=args.tile_tracks,
        max_pilot_samples=args.max_pilot_samples,
    )
    n = sum(b - a for a, b in ranges)
    if api.workspace_bound((n, T, D), 'auto-grouped') > args.work_mib << 20:
        raise MemoryError('Pilot exceeds workspace; reduce --pilot-tracks or --max-pilot-samples')
    x = np.concatenate([_read_rows(args.input, h, a, b - a) for a, b in ranges])
    mask = (
        np.concatenate([_read_rows(args.valid, v, a, b - a) for a, b in ranges])
        if v
        else np.isfinite(x).all(axis=2)
    )
    api._inputs(x, times, mask)
    _unchanged(ids)
    return h, v, times, ids, ranges, x, mask


def _render(run, decision, summary=None):
    title = 'Dense trajectory encoder selection'
    # Full JSON remains visible and downloadable; all user/source-derived text
    # is escaped before HTML insertion. There are no remote scripts or assets.
    selected = decision.get('selected', {})
    status = 'Full-field audit passed' if summary else 'Pilot evidence only'
    body = f'<h1>{title}</h1><p><strong>{status}</strong></p>'
    if selected:
        body += (
            '<h2>Selected encoder</h2><pre>'
            + html.escape(json.dumps(selected, indent=2))
            + '</pre>'
        )
    body += '<p>The pilot winner minimizes complete packet bytes among the passing tested candidates. It is not a global optimum or a promise to beat every baseline on the full field. Position error is checked at supplied sample times. Optional dropping changes coverage.</p>'
    if summary:
        body += (
            '<h2>Full-field result</h2><pre>'
            + html.escape(json.dumps(summary, indent=2))
            + '</pre>'
        )
    rows = decision.get('candidates', [])
    if rows:
        body += '<h2>Measured pilot candidates</h2><div class="table"><table><tr><th>Method</th><th>Complete bytes</th><th>Pass</th><th>Evidence</th></tr>'
        for row in rows:
            body += (
                '<tr><td>'
                + html.escape(str(row.get('method', row.get('label', 'candidate'))))
                + '</td><td>'
                + html.escape(str(row.get('complete_packet_bytes', '—')))
                + '</td><td>'
                + html.escape(str(row.get('passed', False)))
                + '</td><td><pre>'
                + html.escape(json.dumps(row, indent=2))
                + '</pre></td></tr>'
            )
        body += '</table></div>'
    body += (
        '<h2>Decision and provenance</h2><pre>'
        + html.escape(json.dumps(decision, indent=2))
        + '</pre>'
    )
    (run / 'report.html').write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'
        + title
        + '</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:0 20px;color:#17333d}pre{font:13px/1.5 monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f5f5;padding:14px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccdada;padding:8px;vertical-align:top}.table{overflow:auto}td pre{max-height:260px;overflow:auto;min-width:300px}</style>'
        + body
        + '</html>'
    )


def _code_unchanged(plan):
    root = Path(__file__).resolve().parents[1]
    hashes = dict(plan.get('source_code_sha256', {}))
    hashes.update(plan.get('workflow_source_sha256', {}))
    for name, expected in hashes.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Source code changed during the workflow: ' + name)


def _compress(args, run, plan, h, v, times, ids, started):
    import numpy as np
    from trajectory_codec import api, container
    from trajectory_codec.cli import NpyReader, ARCHIVE_MAGIC, U64

    M, T, D = h['shape']
    method = plan['selected']['method']
    options = dict(plan['selected'].get('options', {}))
    if api.workspace_bound((min(M, args.batch_tracks), T, D), method) > args.work_mib << 20:
        raise MemoryError('Encoding batch exceeds workspace; reduce --batch-tracks')
    _code_unchanged(plan)
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=output.name + '.', suffix='.partial', dir=output.parent)
    os.close(fd)
    temporary = Path(name)
    source = mask_source = None
    stats = dict(
        status='complete',
        method=method,
        options=options,
        tracks=M,
        source_visible_samples=0,
        retained_visible_samples=0,
        source_nonempty_tracks=0,
        retained_nonempty_tracks=0,
        packets=0,
        max_error=0.0,
        epsilon=args.epsilon,
        selected_codecs={},
        all_retained_audits_passed=True,
        full_coverage=True,
        error_scope='original-visible-sample-times',
    )
    try:
        source = NpyReader(args.input)
        mask_source = NpyReader(args.valid) if args.valid else None
        with temporary.open('wb') as out:
            identity = json.dumps(
                dict(
                    version=1,
                    shape=list(h['shape']),
                    dtype=h['dtype'].str,
                    batch_tracks=args.batch_tracks,
                ),
                separators=(',', ':'),
            ).encode()
            out.write(ARCHIVE_MAGIC)
            out.write(U64.pack(len(identity)))
            out.write(identity)
            for first in range(0, M, args.batch_tracks):
                count = min(args.batch_tracks, M - first)
                x = source.read(count * T * D).reshape(count, T, D)
                mask = (
                    mask_source.read(count * T).reshape(count, T)
                    if mask_source
                    else np.isfinite(x).all(axis=2)
                )
                opts = dict(options)
                if not np.any(mask):
                    opts.pop('drop_fraction', None)
                packet = api.encode(
                    x,
                    times,
                    mask,
                    args.epsilon,
                    method,
                    threads=args.threads,
                    max_work_bytes=args.work_mib << 20,
                    verify=True,
                    **opts,
                )
                record = api.decode(
                    packet, threads=args.threads, max_work_bytes=args.work_mib << 20
                )
                kept = (
                    np.ones(count, bool)
                    if record.retained_tracks is None
                    else record.retained_tracks
                )
                covered = mask & kept[:, None]
                if (
                    not np.array_equal(record.times, times)
                    or not np.array_equal(record.valid, covered)
                    or record.positions.dtype != x.dtype
                    or np.any(~np.isnan(record.positions[~covered]))
                ):
                    raise ValueError('Final packet identity/mask/dtype/NaN audit failed')
                dropped = int(np.count_nonzero(mask.any(axis=1) & ~kept))
                if dropped > math.floor(args.drop_fraction * int(mask.any(axis=1).sum())):
                    raise ValueError('Final packet exceeds drop budget')
                if record.source_valid is not None and not np.array_equal(
                    record.source_valid, mask
                ):
                    raise ValueError('Original coverage mask changed')
                quality = api.audit(x, record.positions, covered, args.epsilon)
                if not quality['passed']:
                    raise ValueError('Final packet original-sample audit failed')
                stats['max_error'] = max(stats['max_error'], quality['max_error'])
                stats['source_visible_samples'] += int(mask.sum())
                stats['retained_visible_samples'] += int(covered.sum())
                stats['source_nonempty_tracks'] += int(mask.any(axis=1).sum())
                stats['retained_nonempty_tracks'] += int(covered.any(axis=1).sum())
                stats['full_coverage'] &= bool(np.all(kept))
                stats['packets'] += 1
                actual = container.packet_info(packet)['metadata']['method']
                stats['selected_codecs'][actual] = stats['selected_codecs'].get(actual, 0) + 1
                out.write(U64.pack(len(packet)))
                out.write(packet)
                print(json.dumps(dict(phase='compress', tracks=first + count, of=M)), flush=True)
            out.flush()
            os.fsync(out.fileno())
        _unchanged(ids)
        _code_unchanged(plan)
        # A hard-link publication is atomic and refuses an existing path, even
        # if another writer created it after our initial overlap check.
        os.link(temporary, output)
        temporary.unlink()
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        if source:
            source.close()
        if mask_source:
            mask_source.close()
    stats.update(
        output=str(output.resolve()),
        bytes=output.stat().st_size,
        seconds_including_pilot=time.monotonic() - started,
        track_coverage=stats['retained_nonempty_tracks'] / stats['source_nonempty_tracks']
        if stats['source_nonempty_tracks']
        else 1.0,
        sample_coverage=stats['retained_visible_samples'] / stats['source_visible_samples']
        if stats['source_visible_samples']
        else 1.0,
    )
    if not stats['full_coverage']:
        stats['error_scope'] = 'retained-original-visible-sample-times'
    return stats


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.command == 'capabilities':
        from trajectory_common.capabilities import (
            CATALOGUE_VERSION,
            list_capabilities,
            describe_capability,
            profiles,
        )

        filters = {
            k: getattr(args, k)
            for k in ('scope', 'maturity', 'dimensions', 'dtype', 'visibility', 'topology')
        }
        try:
            if args.describe:
                detail = describe_capability(args.describe)
                if detail['kind'] == 'profile':
                    eligible = {x['id'] for x in list_capabilities(**filters)}
                    if not all(m['capability_id'] in eligible for m in detail['members']):
                        raise ValueError(
                            'Profile members are outside the requested compatibility filters'
                        )
                elif args.describe not in {x['id'] for x in list_capabilities(**filters)}:
                    raise ValueError('Capability is outside the requested compatibility filters')
                result = dict(schema=1, catalogue_version=CATALOGUE_VERSION, capability=detail)
            else:
                cards = list_capabilities(**filters)
                result = dict(
                    schema=1,
                    catalogue_version=CATALOGUE_VERSION,
                    count=len(cards),
                    capabilities=cards,
                    profiles=[
                        dict(id=k, candidate_count=v['candidate_count'])
                        for k, v in profiles(args.scope).items()
                        if all(m['capability_id'] in {x['id'] for x in cards} for m in v['members'])
                    ],
                    details_command='trajectory-agent capabilities --describe ID',
                    meaning='Static declared input compatibility only; dependencies are not probed and runtime validation/audits remain authoritative',
                )
        except (ValueError, TypeError) as error:
            p.error(str(error))
        print(
            json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False), flush=True
        )
        return 0
    run_owned = False
    try:
        if (
            not 1 <= args.pilot_tracks <= 512
            or not 1 <= args.tile_tracks <= 256
            or not 1 <= args.max_pilot_samples <= 262144
            or not 1 <= args.work_mib <= args.memory_mib
            or not math.isfinite(args.wall_seconds)
            or args.wall_seconds <= 0
        ):
            raise ValueError('Invalid pilot, workspace or time bounds')
        if args.command != 'inspect' and (
            not math.isfinite(args.epsilon)
            or args.epsilon <= 0
            or not 0 <= args.drop_fraction <= 0.25
            or not 1 <= args.batch_tracks <= 4096
        ):
            raise ValueError('Invalid error, drop or batch bounds')
        if args.command != 'inspect' and (
            not 0 <= args.search_max_nodes <= 65536
            or args.search_cache_mib is not None
            and not 0 <= args.search_cache_mib <= args.work_mib
            or args.search_max_leaf_trials is not None
            and args.search_max_leaf_trials < 1
        ):
            raise ValueError('Invalid pilot search bounds')
        from trajectory_codec.cli import set_limits

        set_limits(args.threads, args.memory_mib, args.cpu_seconds)
        started = time.monotonic()

        def timeout(signum, frame):
            raise TimeoutError('Whole-action wall deadline exhausted')

        signal.signal(signal.SIGALRM, timeout)
        signal.setitimer(signal.ITIMER_REAL, args.wall_seconds)
        args.input = args.input.resolve(strict=True)
        if args.times:
            args.times = args.times.resolve(strict=True)
        if args.valid:
            args.valid = args.valid.resolve(strict=True)
        run = args.output_dir or (
            args.output.with_suffix('.run')
            if args.command == 'compress'
            else Path('trajectory-agent-run')
        )
        if run.exists() and (not run.is_dir() or any(run.iterdir())):
            raise ValueError('Output run directory must be absent or empty')
        inputs = [x.resolve() for x in (args.input, args.times, args.valid) if x]
        if any(run.resolve() == x or run.resolve() in x.parents for x in inputs):
            raise ValueError('Run directory cannot contain source inputs')
        reserved = {
            'decision.json',
            'evidence.json',
            'summary.json',
            'report.html',
            'inspect.json',
            'failure.json',
        }
        if args.command == 'compress' and (
            args.output.resolve() == run.resolve()
            or (args.output.resolve().parent == run.resolve() and args.output.name in reserved)
        ):
            raise ValueError(
                'Archive path collides with the run directory or a reserved run artifact'
            )
        if args.command == 'compress' and (
            args.output.exists() or args.output.is_symlink() or args.output.resolve() in inputs
        ):
            raise ValueError('Archive output must be new and differ from inputs')
        run.mkdir(parents=True, exist_ok=True)
        run_owned = True
        h, v, times, ids, ranges, x, mask = _source(args)
        from .selection import profile_field, select_encoder
        import resource

        resources = dict(
            threads=args.threads,
            hard_address_space_mib=resource.getrlimit(resource.RLIMIT_AS)[0] / (1 << 20),
            packet_work_mib=args.work_mib,
            whole_action_cpu_seconds=resource.getrlimit(resource.RLIMIT_CPU)[0],
            whole_action_wall_seconds=args.wall_seconds,
            affinity=sorted(os.sched_getaffinity(0)),
            requested_limits=dict(memory_mib=args.memory_mib, cpu_seconds=args.cpu_seconds),
        )
        common = dict(
            source_files=ids,
            input_shape=list(h['shape']),
            source_dtype=h['dtype'].str,
            pilot_source_tiles=[list(r) for r in ranges],
            summary_scope='pilot geometry; whole-file content fingerprints',
            resources=resources,
            workflow_source_sha256={
                'trajectory_agent/cli.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            },
        )
        if args.command == 'inspect':
            decision = dict(
                schema=1,
                summary=profile_field(
                    x,
                    times,
                    mask,
                    pilot_tracks=len(x),
                    tile_tracks=args.tile_tracks,
                    max_pilot_samples=args.max_pilot_samples,
                    max_work_bytes=args.work_mib << 20,
                ),
                **common,
            )
            _json(run / 'inspect.json', decision)
            _render(run, decision)
        else:
            decision = select_encoder(
                x,
                times,
                mask,
                args.epsilon,
                profile=args.profile,
                pilot_tracks=len(x),
                tile_tracks=args.tile_tracks,
                max_pilot_samples=args.max_pilot_samples,
                max_work_bytes=args.work_mib << 20,
                threads=args.threads,
                drop_fraction=args.drop_fraction,
                data_id=ids,
                search_cache_bytes=None
                if args.search_cache_mib is None
                else args.search_cache_mib << 20,
                search_max_nodes=args.search_max_nodes,
                search_max_leaf_trials=args.search_max_leaf_trials,
            )
            decision.update(common)
            decision['data_identity']['full_field_content_hash_computed'] = True
            decision['data_identity']['full_field_hash_scope'] = (
                'streamed raw NPY file bytes, source_files SHA-256'
            )
            decision['encoding_batch_tracks'] = args.batch_tracks
            decision['comparison_shape_warning'] = (
                'Pilot packets differ in track count from full-field batches; relative size/cost may change.'
                if any(b - a != min(args.batch_tracks, h['shape'][0]) for a, b in ranges)
                else None
            )
            _json(run / 'decision.json', decision)
            _json(run / 'evidence.json', decision['candidates'])
            _render(run, decision)
            if args.command == 'compress':
                summary = _compress(args, run, decision, h, v, times, ids, started)
                import resource

                summary['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
                _json(run / 'summary.json', summary)
                _render(run, decision, summary)
        _unchanged(ids)
        signal.setitimer(signal.ITIMER_REAL, 0)
        print(
            json.dumps(
                dict(
                    status='complete',
                    command=args.command,
                    run=str(run.resolve()),
                    report=str((run / 'report.html').resolve()),
                )
            ),
            flush=True,
        )
        return 0
    except (ValueError, TypeError, OSError, MemoryError, TimeoutError) as error:
        signal.setitimer(signal.ITIMER_REAL, 0)
        if run_owned and run.is_dir():
            try:
                failure = dict(
                    status='failed',
                    command=args.command,
                    error_type=type(error).__name__,
                    error=str(error),
                )
                if hasattr(error, 'plan'):
                    failure['plan'] = error.plan
                    _json(run / 'evidence.json', error.plan.get('candidates', []))
                _json(run / 'failure.json', failure)
            except OSError:
                pass
        print('trajectory-agent: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())

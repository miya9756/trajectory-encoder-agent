#!/usr/bin/env python
"""The byte table of the half-pixel .tgs batch, set beside the point-field archives of the same scenes.

For every tgs-px/<group>/<scene>.tgs: rows and frames kept, the static share, the half-pixel bounds, the complete file
split by part, and the audit; beside it the point-field archives (runs/, positions and rotation vectors of every source
row at eps = 0.0005 x the first frame's diagonal) and the ratio of the two position bounds. "Tracks" is what both code:
the .tgs file less its appearance and scale parts (positions, rotations, static rows, the row order and the index).
An optional play-check file (playcheck.mjs run over the URLs of tgs-px/scenes.json, one JSON line each, in that
order) adds the browser columns.

Writes tgs-px/table.csv and tgs-px/table.md. With --dir tgs-sh, the same for the eight scenes whose SH change over
time (make_tgs_sh_jobs.py): "tracks" then also leaves out the moving base colour, which has columns of its own, with
the displayed-colour shift against the model (sh_colour_shift.py, logs/sh_shift__<group>__<scene>.json).
Usage: python tgs_table.py [--dir tgs-sh] [PLAYCHECK_JSONL]
"""
import csv, glob, json, os, sys

W = '/media/disk1/experiments/siggraph25-tea'
MB = 1e6

args = sys.argv[1:]
D = 'tgs-px'
if args[:1] == ['--dir']:
    D, args = args[1], args[2:]
PRUNED = {'tgs-px': 'exports-pruned-open', 'tgs-sh': 'exports-sh-pruned-open'}[D]
bounds = json.load(open(f'{W}/bounds_px.v2.json'))['scenes']
archives = {f"{r['group']}/{r['scene']}": r for r in csv.DictReader(open(f'{W}/results.csv'))}
# The play check prints one line per URL of tgs-px/scenes.json, in that order (names repeat across the two fields).
play = {}
if args:
    order = [s['key'] for s in json.load(open(f'{W}/{D}/scenes.json'))['scenes']]
    lines = [json.loads(line) for line in open(args[0]) if line.strip()]
    for key, d in zip(order, lines):
        assert d['name'] == key.split('/')[1], (key, d['name'])
        play[key] = d

rows = []
for path in sorted(glob.glob(f'{W}/{D}/*/*.tgs')):
    group, scene = path.split('/')[-2], os.path.basename(path)[:-4]
    key = f'{group}/{scene}'
    s = json.load(open(path + '.run/summary.json'))
    st = s['storage']
    a = archives.get(key, {})
    b = bounds[key]
    prune = f'{W}/{PRUNED}/{key}/pruning.json'
    source_rows = json.load(open(prune))['rows']['source'] if os.path.exists(prune) else s['rows']
    tracks = st['total'] - st['appearance'] - st.get('scale', 0) - st.get('dc', 0)
    arch = (int(a['position_bytes']) + int(a['rotvec_bytes'])) if a.get('position_bytes') and a.get('rotvec_bytes') else None
    audits = all(s[k]['passed'] for k in ('position', 'rotvec', 'scale', 'dc') if k in s)
    row = dict(
        scene=key, source_rows=source_rows, rows=s['rows'], frames=s['frames'], static_rows=s['static_rows'],
        static_share=round(s['static_rows'] / s['rows'], 3), eps_position=s['epsilon']['position'],
        eps_rotvec=s['epsilon']['rotvec'], eps_scale=s['epsilon'].get('scale'),
        eps_vs_archive=round(s['epsilon']['position'] / float(a['position_eps']), 3) if a.get('position_eps') else None,
        block=s['selected'], bytes=st['total'], position=st['position'], rotvec=st['rotvec'], scale=st.get('scale', 0),
        static=st['static'], appearance=st['appearance'], row_order=st['row_order'], index=st['index'], tracks=tracks,
        archive_tracks=arch, tracks_vs_archive=round(tracks / arch, 3) if arch else None,
        bits_per_sample=round(8 * tracks / (s['rows'] * s['frames']), 3), audits_passed=audits and s['status'] == 'pass',
        encode_seconds=round(s['elapsed_seconds']), peak_rss_mib=round(s['peak_rss_mib']),
    )
    if 'dc' in s['epsilon']:
        shift = json.load(open(f"{W}/logs/sh_shift__{group}__{scene}.json"))
        assert shift['file'] == path and shift['dc_within_bound'], key
        cam, worst = shift['shift_255']['camera'], shift['shift_255']['worst']
        row.update(eps_dc=s['epsilon']['dc'], dc=st['dc'], dc_max_error=s['dc']['max_error'],
                   rest_rms_departure=s['sh_held']['rest_rms_departure'], sh_rest_rms_error=s['appearance']['sh_rest_rms_error'],
                   **{f'{w}_{m}_{q}': g[m][q] for w, g in (('camera', cam), ('worst', worst))
                      for m in ('hold', 'dc', 'palette', 'total') for q in ('median', 'p90', 'p99')})
    p = play.get(key)
    if p:
        row.update(shown_fps=p['shownFps'], stalls=p['stalls'], late_frames=p['lateFrames'],
                   block_share_max=p['blockShareMax'], eval_ms_p50=p['evalMsP50'], preroll_ms=p['prerollMs'])
    rows.append(row)

with open(f'{W}/{D}/table.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)

fmt = lambda b: '%.2f' % (b / MB)
lines = ['| Scene | Gaussians kept x frames | Static | eps vs archives | .tgs MB | moving positions | moving rotations | static rows | scale | appearance | order + index | tracks vs archives | Audit |',
         '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
for r in rows:
    kept = f"{r['rows']:,}" if r['rows'] == r['source_rows'] else f"{r['rows']:,} of {r['source_rows']:,}"
    lines.append(f"| {r['scene']} | {kept} x {r['frames']} | {r['static_share']:.0%} | {r['eps_vs_archive']} | {fmt(r['bytes'])} | "
                 f"{fmt(r['position'])} | {fmt(r['rotvec'])} | {fmt(r['static']) if r['static'] else ''} | {fmt(r['scale']) if r['scale'] else ''} | "
                 f"{fmt(r['appearance'])} | {fmt(r['row_order'] + r['index'])} | {r['tracks_vs_archive']} | {'pass' if r['audits_passed'] else 'FAIL'} |")
total = sum(r['bytes'] for r in rows)
lines += ['', f"{len(rows)} scenes, {total / MB:.1f} MB in all; every audit {'passed' if all(r['audits_passed'] for r in rows) else 'did NOT pass'}."]
if play:
    played = [r for r in rows if 'shown_fps' in r]
    lo = lambda k: min(r[k] for r in played)
    hi = lambda k: max(r[k] for r in played)
    lines.append(f"Played {len(played)} scenes, 10 s each after the preroll (playcheck.mjs, headless Chrome, 1200x900): "
                 f"{lo('shown_fps')} to {hi('shown_fps')} fps shown, {sum(r['stalls'] for r in played)} stalls, "
                 f"{sum(r['late_frames'] for r in played)} late frames, block decoding at most {lo('block_share_max'):.0%} to "
                 f"{hi('block_share_max'):.0%} of a block's playing time, preroll {lo('preroll_ms') / 1000:.1f} to {hi('preroll_ms') / 1000:.1f} s.")
if any('dc' in r for r in rows):
    q3 = lambda r, k: f"{r[k + '_median']:.1f} / {r[k + '_p90']:.1f} / {r[k + '_p99']:.1f}"
    lines += ['', '| Scene | eps dc | moving base colour MB | hold, camera | base colour, camera | palette, camera | total, camera | hold, worst of 64 | total, worst of 64 |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        lines.append(f"| {r['scene']} | {r['eps_dc']:.4f} | {fmt(r['dc'])} | {q3(r, 'camera_hold')} | {q3(r, 'camera_dc')} | "
                     f"{q3(r, 'camera_palette')} | {q3(r, 'camera_total')} | {q3(r, 'worst_hold')} | {q3(r, 'worst_total')} |")
    lines += ['', 'Displayed-colour shift against the trained model, in 1/255, median / p90 / p99 over every Gaussian and frame '
              '(sh_colour_shift.py), from the opening camera and as the worst of 64 directions. hold: SH degrees 1 to 3 at '
              "each Gaussian's time mean instead of moving; base colour: the DC's bound (eps dc, at most 2/255); palette: "
              'the k-means codebook that codes degrees 1 to 3 in every .tgs file; total: the file against the model.']
open(f'{W}/{D}/table.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))

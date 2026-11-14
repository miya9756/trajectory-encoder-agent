"""Render the selection-console animation from recorded selector traces.

    python render.py data.json points.npz OUT.mp4 [--frame SECONDS OUT.png]

Every size, error and verdict shown comes from data.json (a real run of the
selector); durations are the measured candidate times, stretched for viewing.
"""

import json
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, SS, FPS = 1280, 720, 2, 30
FFMPEG = '/home/mingyang/.local/bin/ffmpeg'
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf'
BG = (6, 8, 10)
AMBER = (255, 150, 30)
DIM = (110, 66, 16)
FAINT = (44, 28, 10)
GREEN = (70, 238, 125)
RED = (255, 64, 52)
CYAN = (110, 225, 255)
PALE = (238, 226, 204)

_fonts = {}


def font(size):
    if size not in _fonts:
        _fonts[size] = ImageFont.truetype(FONT, int(size * SS))
    return _fonts[size]


def mix(a, b, k):
    k = max(0.0, min(1.0, k))
    return tuple(int(round(a[i] + (b[i] - a[i]) * k)) for i in range(3))


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


class Canvas:
    def __init__(self):
        self.image = Image.new('RGB', (W * SS, H * SS), BG)
        self.d = ImageDraw.Draw(self.image)

    def poly(self, points, fill=None, outline=None, width=1):
        pts = [(x * SS, y * SS) for x, y in points]
        if fill is not None:
            self.d.polygon(pts, fill=fill)
        if outline is not None:
            self.d.line(pts + [pts[0]], fill=outline, width=int(width * SS), joint='curve')

    def line(self, points, colour, width=1):
        self.d.line([(x * SS, y * SS) for x, y in points], fill=colour, width=int(width * SS))

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, width=1):
        self.d.rectangle(
            [x0 * SS, y0 * SS, x1 * SS, y1 * SS],
            fill=fill,
            outline=outline,
            width=int(width * SS) if outline else 0,
        )

    def text(self, x, y, value, colour=AMBER, size=12, anchor='la'):
        self.d.text((x * SS, y * SS), value, fill=colour, font=font(size), anchor=anchor)

    def dot(self, x, y, r, colour):
        self.d.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=colour)

    def chamfer(self, x0, y0, x1, y1, cut=12, **kw):
        self.poly(
            [
                (x0 + cut, y0),
                (x1, y0),
                (x1, y1 - cut),
                (x1 - cut, y1),
                (x0, y1),
                (x0, y0 + cut),
            ],
            **kw,
        )

    def hatch(self, x0, y0, x1, y1, colour, step=9):
        for k in range(int(x0 - (y1 - y0)), int(x1), step):
            a = (max(k, x0), y1 - (max(k, x0) - k))
            b = (min(k + (y1 - y0), x1), y1 - (min(k + (y1 - y0), x1) - k))
            if a[0] < b[0]:
                self.line([a, b], colour, 1)

    def frame(self):
        return self.image.resize((W, H), Image.LANCZOS)


def commas(n):
    return format(int(n), ',')


# ---------------------------------------------------------------- content

MESH_NAMES = {
    'MDZ': ('MDZ', 'AUTHOR CODEC'),
    'model': ('MDZ + LATTICE', 'SHARED MODEL'),
    'ordering': ('MDZ + MORTON', 'REORDERED'),
    'combined': ('MDZ + MORTON + LATTICE', 'BOTH'),
    'basis': ('LINEAR BASE + MDZ', 'RANK 64, INTEGER'),
}
RULES = (
    'DECODE FROM STORED BYTES',
    'AUDIT EVERY OBSERVATION',
    'COUNT THE COMPLETE ARCHIVE',
    'FAILED OR PARTIAL NEVER WINS',
    'TIE KEEPS THE EARLIER',
    'LIMITS ARE NEVER RAISED',
)


def build_case(raw, kind):
    if kind == 'mesh':
        n, t, _ = raw['shape']
        case = dict(
            tag='CASE 01',
            title='ANIMATED MESH',
            lines=[
                ('FIELD', 'AJ, SNATCH'),
                ('SOURCE', 'DEFORMINGTHINGS4D'),
                ('VERTICES', commas(n)),
                ('FRAMES', commas(t)),
                ('TRIANGLES', commas(raw['faces'])),
                ('TOLERANCE', '0.05% OF SIZE'),
                ('SCOPE', 'MESH'),
                ('PROFILE', 'MDZ SELECTOR + BASE'),
            ],
            positions=n * t,
            cols=3,
            stretch=2.3,
        )
        cands = []
        for c in raw['cands']:
            name, sub = MESH_NAMES[c['label']]
            cands.append(dict(c, name=name, sub=sub))
    else:
        n, t, _ = raw['shape']
        case = dict(
            tag='CASE 02',
            title='POINTS WITH BIRTHS',
            lines=[
                ('FIELD', 'GROWFIELDS BAKE'),
                ('SOURCE', 'GROWING PLANT'),
                ('TRACKS', commas(n)),
                ('FRAMES', commas(t)),
                ('OBSERVED', commas(raw['visible'])),
                ('TOLERANCE', '0.5 UNITS'),
                ('SCOPE', 'OBSERVED FIELD'),
                ('PROFILE', 'BALANCED (10)'),
            ],
            positions=raw['visible'],
            cols=5,
            stretch=1.05,
        )
        cands = []
        for c in raw['cands']:
            cands.append(
                dict(c, name=c['label'].upper().replace('-', ' '), sub=c['engine'].upper())
            )
    start = 2.2
    best = None
    for c in cands:
        c['t0'] = start
        c['dur'] = max(1.0, c['seconds'] * case['stretch'])
        start += c['dur'] + 0.25
        c['t1'] = c['t0'] + c['dur']
        c['took'] = False
        if c['status'] == 'pass' and (best is None or c['bytes'] < best['bytes']):
            best, c['took'] = c, True
    case.update(cands=cands, verdict=start + 0.3, end=start + 5.0, winner=best, raw=raw)
    return case


# ---------------------------------------------------------------- drawing


def backdrop(cv, t, case_label):
    for y in range(0, H, 4):
        cv.line([(0, y), (W, y)], (9, 11, 13), 1)
    for k in range(-2, 30):
        x = k * 48 + (t * 6) % 48
        cv.line([(x, 46), (x - 40, H)], (11, 13, 15), 1)
    cv.rect(0, 0, W, 44, fill=(14, 10, 6))
    cv.line([(0, 44), (W, 44)], AMBER, 2)
    cv.poly([(0, 0), (300, 0), (276, 44), (0, 44)], fill=AMBER)
    cv.text(16, 22, 'SELECTION CONSOLE', BG, 17, 'lm')
    cv.text(318, 22, 'TRAJECTORY ENCODER AGENT', AMBER, 13, 'lm')
    cv.text(W - 16, 22, case_label, PALE, 13, 'rm')
    blink = int(t * 2) % 2 == 0
    cv.dot(W - 16 - 8 * len(case_label) - 22, 22, 4, GREEN if blink else DIM)
    cv.line([(0, H - 26), (W, H - 26)], DIM, 1)
    cv.text(16, H - 13, 'ONE RECORD  /  ONE CATALOGUE  /  ONE ADAPTER  /  ONE LOOP  /  ONE REGISTRY', DIM, 10, 'lm')
    cv.text(W - 16, H - 13, 'T+%06.2f' % t, DIM, 10, 'rm')


def panel(cv, x0, y0, x1, y1, title, colour=AMBER):
    cv.chamfer(x0, y0, x1, y1, cut=10, fill=(10, 12, 14), outline=colour, width=1.5)
    width = 9.7 * len(title) + 22
    cv.poly([(x0 + 10, y0), (x0 + width, y0), (x0 + width - 12, y0 + 18), (x0, y0 + 18), (x0, y0 + 10)], fill=colour)
    cv.text(x0 + 10, y0 + 9, title, BG, 11, 'lm')


def points_view(cv, pts, valid, t, x0, y0, x1, y1, axes, colour):
    frames = pts.shape[1]
    f = int(t * 14) % frames
    a, b = axes
    seen = np.where(valid[..., None], pts, np.nan)[..., [a, b]].reshape(-1, 2)
    lo = np.nanpercentile(seen, 0.5, axis=0)
    hi = np.nanpercentile(seen, 99.5, axis=0)
    scale = min((x1 - x0 - 24) / (hi[0] - lo[0]), (y1 - y0 - 24) / (hi[1] - lo[1]))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    mid = (lo + hi) / 2
    for trail, shade in ((6, 0.18), (3, 0.38), (0, 1.0)):
        g = max(0, f - trail)
        keep = valid[:, g]
        u = cx + (pts[keep, g, a] - mid[0]) * scale
        v = cy - (pts[keep, g, b] - mid[1]) * scale
        c = mix(BG, colour, shade)
        for px, py in zip(u.tolist(), v.tolist()):
            if not (x0 + 3 < px < x1 - 3 and y0 + 3 < py < y1 - 16):
                continue
            cv.rect(px - 0.7, py - 0.7, px + 0.7, py + 0.7, fill=c)
    cv.text(x0 + 8, y1 - 10, 'FRAME %03d / %03d' % (f + 1, frames), DIM, 9, 'lm')
    cv.text(x1 - 8, y1 - 10, '%d SHOWN' % int(valid[:, f].sum()), DIM, 9, 'rm')


def input_panel(cv, case, pts, valid, t, axes):
    panel(cv, 20, 60, 318, 660, 'INPUT')
    cv.rect(32, 88, 306, 372, outline=DIM, width=1)
    points_view(cv, pts, valid, t, 32, 88, 306, 372, axes, CYAN)
    y = 392
    shown = int(max(0.0, t - 0.3) / 0.16)
    for i, (key, value) in enumerate(case['lines']):
        if i >= shown:
            break
        cv.text(34, y, key, DIM, 11, 'lm')
        cv.text(304, y, value, PALE if key != 'SCOPE' else GREEN, 11, 'rm')
        cv.line([(34, y + 12), (304, y + 12)], FAINT, 1)
        y += 26
    if t > 1.7:
        cv.text(34, y + 14, 'ADMITTED. LIMITS: 1 CPU, 256 MiB', AMBER, 10, 'lm')


def lamp(cv, x, y, label, state, t):
    colour = {0: FAINT, 1: AMBER if int(t * 8) % 2 else DIM, 2: GREEN, 3: RED}[state]
    cv.rect(x, y, x + 9, y + 9, fill=colour)
    cv.text(x + 14, y + 5, label, mix(DIM, PALE, 0.5 if state else 0.0), 9, 'lm')


def candidate(cv, c, case, t, x0, y0, x1, y1, small, best_now):
    done = t >= c['t1']
    active = c['t0'] <= t < c['t1']
    verdict = t >= case['verdict']
    winner = c is case['winner']
    dominated = c['status'] != 'pass'
    edge = FAINT if t < c['t0'] else AMBER
    fill = (10, 12, 14)
    if done:
        edge = RED if dominated else GREEN
    if verdict:
        if winner:
            pulse = 0.5 + 0.5 * math.sin((t - case['verdict']) * 9)
            fill = mix((8, 40, 20), (14, 84, 40), pulse)
            edge = GREEN
        else:
            edge = mix(RED, FAINT, 0.55) if dominated else mix(GREEN, FAINT, 0.7)
    if active:
        edge = mix(AMBER, PALE, 0.5 + 0.5 * math.sin(t * 14))
    cv.chamfer(x0, y0, x1, y1, cut=12, fill=fill, outline=edge, width=2 if (active or winner and verdict) else 1.3)
    name_colour = PALE if t >= c['t0'] else DIM
    if small:
        words, first = c['name'].split(' '), ''
        while words and len(first) + len(words[0]) + 1 <= 15:
            first = (first + ' ' + words.pop(0)).strip()
        cv.text(x0 + 10, y0 + 15, first, name_colour, 9.5, 'lm')
        cv.text(x0 + 10, y0 + 28, ' '.join(words), name_colour, 9.5, 'lm')
        cv.text(x0 + 10, y0 + 42, c['sub'], DIM, 8, 'lm')
    else:
        cv.text(x0 + 12, y0 + 16, c['name'], name_colour, 13, 'lm')
        cv.text(x0 + 12, y0 + 33, c['sub'], DIM, 9.5, 'lm')
    # stage lamps
    p = (t - c['t0']) / c['dur']
    stop_at = 0.7
    if dominated:
        states = [3 if p >= stop_at else (1 if p >= 0 else 0), 0, 0]
    else:
        states = [
            2 if p >= 0.55 else (1 if p >= 0 else 0),
            2 if p >= 0.75 else (1 if p >= 0.55 else 0),
            2 if p >= 1.0 else (1 if p >= 0.75 else 0),
        ]
    ly = y0 + (58 if small else 50)
    if small:
        for i, label in enumerate(('E', 'D', 'A')):
            lamp(cv, x0 + 12 + i * 32, ly, label, states[i], t)
    else:
        for i, label in enumerate(('ENCODE', 'DECODE', 'AUDIT')):
            lamp(cv, x0 + 12 + i * 62, ly, label, states[i], t)
    # progress bar
    by = ly + 18
    cv.rect(x0 + 12, by, x1 - 12, by + 4, fill=FAINT)
    frac = max(0.0, min(1.0, p))
    if dominated:
        frac = min(frac, stop_at)
    if p > 0:
        cv.rect(x0 + 12, by, x0 + 12 + (x1 - x0 - 24) * frac, by + 4, fill=RED if dominated and p >= stop_at else AMBER)
    # readouts
    ry = by + (22 if small else 26)
    big = 14 if small else 20
    if dominated:
        if p >= stop_at:
            cv.hatch(x0 + 12, ry - 9, x1 - 12, y1 - (30 if small else 34), mix(BG, RED, 0.35))
            cv.text(x0 + 14, ry + 2, 'STOPPED EARLY', RED, 12 if small else 15, 'lm')
            cv.text(x0 + 14, ry + 24, 'ALREADY ' + commas(c['bound']) + ' B', PALE, 10, 'lm')
            cv.text(x0 + 14, ry + 62, 'NO SIZE ON RECORD', mix(RED, PALE, 0.3), 9.5, 'lm')
            cv.text(x0 + 14, ry + 40, 'BEST IS ' + commas(case['cands'][0]['bytes']) + ' B', PALE, 10, 'lm')
        elif p >= 0:
            cv.text(x0 + 14, ry + 2, 'WRITING ...', AMBER, 11, 'lm')
    else:
        if p >= 0.55:
            shown = c['bytes'] if p >= 0.62 else int(c['bytes'] * (0.3 + 0.7 * (p - 0.55) / 0.07))
            cv.text(x0 + 14, ry + 4, commas(shown) + ' B', PALE, big, 'lm')
        elif p >= 0:
            cv.text(x0 + 14, ry + 4, 'ENCODING ...', AMBER, 11, 'lm')
        if p >= 1.0:
            ey = ry + (22 if small else 30)
            cv.text(x0 + 14, ey, 'ERR' if small else 'WORST ERROR', DIM, 8.5 if small else 9.5, 'lm')
            cv.text(x1 - 14, ey, '%.3f TOL' % c['err'], GREEN, 8.5 if small else 9.5, 'rm')
            cv.rect(x0 + 14, ey + 9, x1 - 14, ey + 13, fill=FAINT)
            cv.rect(x0 + 14, ey + 9, x0 + 14 + (x1 - x0 - 28) * min(1.0, c['err']), ey + 13, fill=GREEN)
    # status strip
    sy = y1 - (24 if small else 28)
    label, colour, solid = 'WAITING', FAINT, False
    if active:
        label, colour = 'RUNNING', AMBER
    if done:
        if dominated:
            label, colour = 'CANNOT WIN', RED
        elif c is best_now:
            label, colour = ('SMALLEST' if small else 'PASS: SMALLEST'), GREEN
        else:
            label, colour = ('PASS, LARGER' if small else 'PASS: LARGER'), mix(GREEN, DIM, 0.45)
    if verdict:
        if winner:
            label, colour, solid = 'SELECTED', GREEN, True
        elif not dominated:
            label, colour = 'NOT SELECTED', mix(GREEN, FAINT, 0.6)
    if solid:
        cv.rect(x0 + 10, sy, x1 - 22, y1 - 8, fill=colour)
        cv.text(x0 + 16, (sy + y1 - 8) / 2, label, BG, 11 if small else 13, 'lm')
    else:
        cv.line([(x0 + 10, sy), (x1 - 22, sy)], colour, 1)
        cv.text(x0 + 12, (sy + y1 - 8) / 2 + 1, label, colour, 9.5 if small else 11, 'lm')


def grid(case):
    cols = case['cols']
    x0, x1, y0, y1 = 334, 958, 60, 660
    count = len(case['cands'])
    rows = math.ceil(count / cols)
    gap = 12
    top = y0 + 26
    width = (x1 - x0 - gap * (cols - 1)) / cols
    height = min(250 if cols == 3 else 262, (y1 - top - gap * (rows - 1)) / rows)
    boxes = []
    for i in range(count):
        r, k = divmod(i, cols)
        inrow = min(cols, count - r * cols)
        offset = (cols - inrow) * (width + gap) / 2
        bx = x0 + offset + k * (width + gap)
        by = top + r * (height + gap)
        boxes.append((bx, by, bx + width, by + height))
    return boxes


def right_panel(cv, case, t):
    panel(cv, 974, 60, 1260, 372, 'SMALLEST SO FAR')
    best = None
    for c in case['cands']:
        if c['took'] and t >= c['t1']:
            best = c
    if best is None:
        cv.text(1117, 150, 'NONE YET', DIM, 20, 'mm')
        cv.text(1117, 180, 'NOTHING HAS PASSED', DIM, 10, 'mm')
    else:
        flash = max(0.0, 1 - (t - best['t1']) / 0.5)
        colour = mix(GREEN, PALE, flash)
        cv.text(992, 100, best['name'], colour, 11 if len(best['name']) > 18 else 13, 'lm')
        cv.text(992, 138, commas(best['bytes']), PALE, 30, 'lm')
        cv.text(1244, 144, 'BYTES', DIM, 10, 'rm')
        bits = 8 * best['bytes'] / case['positions']
        cv.text(992, 182, '%.2f' % bits, CYAN, 24, 'lm')
        cv.text(1244, 186, 'BITS / POSITION', DIM, 10, 'rm')
        ratio = 96 / bits
        cv.text(992, 222, '%.0fx' % ratio, CYAN, 24, 'lm')
        cv.text(1244, 226, 'SMALLER THAN RAW', DIM, 10, 'rm')
        # size bars of everything that passed so far
        y = 252
        passed = [c for c in case['cands'] if c['status'] == 'pass' and t >= c['t1']]
        top = max(c['bytes'] for c in passed)
        h = min(9, (360 - y) / max(1, len(passed)) - 2)
        for c in passed:
            w = 252 * c['bytes'] / top
            cv.rect(992, y, 992 + w, y + h, fill=GREEN if c is best else mix(BG, AMBER, 0.55))
            y += h + 2
    panel(cv, 974, 386, 1260, 660, 'RULES OF THE LOOP')
    progress = sum(1 for c in case['cands'] if t >= c['t1']) / len(case['cands'])
    lit = int(round(progress * len(RULES)))
    if t >= case['verdict']:
        lit = len(RULES)
    for i, rule in enumerate(RULES):
        on = i < lit
        y = 426 + i * 30
        cv.rect(990, y - 5, 1000, y + 5, fill=GREEN if on else FAINT)
        cv.text(1010, y, rule, PALE if on else DIM, 10, 'lm')
    if t >= case['verdict']:
        cv.text(990, 622, 'SEARCH COMPLETE', GREEN, 13, 'lm')
        cv.text(990, 642, '%d TRIED, %d PASSED' % (len(case['cands']), sum(c['status'] == 'pass' for c in case['cands'])), PALE, 10, 'lm')


def log_line(case, t):
    line = '> admit input, read profile, %d candidates in order' % len(case['cands'])
    for c in case['cands']:
        if t >= c['t0']:
            line = '> %s: encode' % c['name'].lower()
            p = (t - c['t0']) / c['dur']
            if c['status'] != 'pass':
                if p >= 0.7:
                    line = '> %s: bytes already written exceed the best archive. stopped, no size on record' % c['name'].lower()
            elif p >= 1:
                line = '> %s: %s bytes, worst error %.3f of tolerance, pass%s' % (
                    c['name'].lower(), commas(c['bytes']), c['err'], ', new smallest' if c['took'] else '')
            elif p >= 0.75:
                line = '> %s: audit every original observation against the tolerance' % c['name'].lower()
            elif p >= 0.55:
                line = '> %s: decode from the stored bytes alone' % c['name'].lower()
    if t >= case['verdict']:
        w = case['winner']
        line = '> selected %s: %s bytes, the smallest complete archive that passed' % (w['name'].lower(), commas(w['bytes']))
    return line


def selection_scene(cv, case, pts, valid, t, axes):
    backdrop(cv, t, case['tag'] + ': ' + case['title'])
    input_panel(cv, case, pts, valid, t, axes)
    cv.text(336, 70, 'CANDIDATES, IN PROFILE ORDER', AMBER, 11, 'lm')
    cv.line([(336, 80), (956, 80)], DIM, 1)
    small = case['cols'] > 3
    best_now = None
    for c in case['cands']:
        if c['took'] and t >= c['t1']:
            best_now = c
    for c, box in zip(case['cands'], grid(case)):
        candidate(cv, c, case, t, *box, small, best_now)
    right_panel(cv, case, t)
    text = log_line(case, t)
    cv.rect(20, 668, 1260, 690, fill=(12, 10, 8), outline=DIM, width=1)
    cv.text(30, 679, text[: int(max(0, t * 60))] if t < 1.6 else text, PALE, 10.5, 'lm')


def title_scene(cv, t):
    backdrop(cv, t, 'STANDBY')
    k = ease(t / 0.8)
    cv.chamfer(240, 210, 1040, 470, cut=26, fill=(10, 12, 14), outline=mix(BG, AMBER, k), width=2)
    cv.text(640, 270, 'CHOOSING AN ENCODER', mix(BG, PALE, k), 34, 'mm')
    cv.text(640, 318, 'BY MEASUREMENT', mix(BG, AMBER, k), 34, 'mm')
    lines = (
        'RUN A FIXED LIST OF CANDIDATES.',
        'DECODE EACH RESULT FROM ITS STORED BYTES.',
        'CHECK EVERY ORIGINAL OBSERVATION.',
        'KEEP THE SMALLEST COMPLETE ARCHIVE THAT PASSES.',
    )
    for i, line in enumerate(lines):
        shown = ease((t - 0.9 - i * 0.45) / 0.4)
        cv.text(640, 372 + i * 22, line, mix((10, 12, 14), PALE, shown), 12, 'mm')
    cv.text(640, 520, 'ALL NUMBERS BELOW ARE FROM REAL RUNS OF THE SELECTOR', mix(BG, DIM, ease((t - 2.6) / 0.5)), 11, 'mm')


def route_scene(cv, case, routes, t):
    backdrop(cv, t, 'DECODING: ' + case['title'])
    raw = case['raw']
    kind = raw['kind']
    # archive
    panel(cv, 40, 90, 380, 430, 'ARCHIVE')
    rng = np.random.default_rng(5)
    for r in range(11):
        row = ' '.join('%02X' % v for v in rng.integers(0, 256, 10))
        cv.text(58, 128 + r * 17, row, mix(BG, DIM, 0.9), 10, 'lm')
    cv.rect(52, 322, 368, 418, fill=(16, 14, 10), outline=AMBER, width=1)
    cv.text(62, 338, 'HEADER', DIM, 9.5, 'lm')
    cv.text(62, 358, 'CHECKSUM  OK', GREEN if t > 0.6 else DIM, 11, 'lm')
    cv.text(62, 378, 'FORMAT NAME', DIM, 9.5, 'lm')
    cv.text(62, 398, kind, PALE if t > 1.0 else DIM, 11, 'lm')
    # registry
    panel(cv, 440, 90, 840, 610, 'DECODER REGISTRY (FIXED TABLE)')
    names = [r.kind for r in routes if r.kind]
    target = names.index(kind)
    scan = min(target, int(max(0.0, t - 1.4) / 0.11))
    locked = t - 1.4 >= target * 0.11 + 0.2
    for i, name in enumerate(names):
        y = 126 + i * 22.5
        colour = DIM
        if i == scan and t > 1.4:
            colour = GREEN if locked else AMBER
            cv.rect(452, y - 9, 828, y + 9, fill=(12, 60, 30) if locked else (50, 30, 6))
        cv.text(462, y, name, PALE if i == scan and t > 1.4 else colour, 10, 'lm')
    lock_time = 1.4 + target * 0.11 + 0.2
    # arrows
    cv.line([(380, 398), (440, 398)], AMBER if t > 1.0 else FAINT, 2)
    if locked:
        route = routes[[r.kind for r in routes].index(kind)]
        yy = 126 + target * 22.5
        cv.line([(840, yy), (880, yy), (880, 200), (900, 200)], GREEN, 2)
        panel(cv, 900, 90, 1240, 300, 'DECODER', GREEN)
        cv.text(916, 132, 'MODULE', DIM, 9.5, 'lm')
        module = route.module.replace('trajectory_codec.', '')
        cv.text(916, 152, module, PALE, 10, 'lm')
        cv.text(916, 180, 'ENTRY POINT', DIM, 9.5, 'lm')
        cv.text(916, 200, route.entrypoint, PALE, 11, 'lm')
        cv.text(916, 228, 'NEEDS', DIM, 9.5, 'lm')
        cv.text(916, 248, (route.family or 'nothing external').upper() + (' PROGRAM, PATH FROM CALLER' if route.family else ''), PALE, 9.5, 'lm')
        if t > lock_time + 1.0:
            cv.line([(1070, 300), (1070, 330)], GREEN, 2)
            panel(cv, 900, 330, 1240, 610, 'FIELD', GREEN)
            n, frames, _ = raw['shape']
            rows = [
                ('SCOPE', 'MESH' if 'faces' in raw else 'OBSERVED'),
                ('POSITIONS', '%s x %d x 3' % (commas(n), frames)),
                ('NUMBER TYPE', 'FLOAT32'),
                ('TIMES', 'EXACT'),
                ('TRIANGLES', commas(raw['faces']) + ', EXACT') if 'faces' in raw else ('IDENTITIES', 'EXACT'),
                ('WORST ERROR', '%.3f TOL' % case['winner']['err']),
            ]
            if 'decode_seconds' in raw:
                rows.append(('DECODE TIME', '%.2f S' % raw['decode_seconds']))
            for i, (key, value) in enumerate(rows):
                if t < lock_time + 1.0 + i * 0.18:
                    break
                cv.text(916, 372 + i * 30, key, DIM, 10, 'lm')
                cv.text(1224, 372 + i * 30, value, PALE if key != 'WORST ERROR' else GREEN, 10.5, 'rm')
    cv.chamfer(40, 450, 380, 610, cut=10, fill=(10, 12, 14), outline=DIM, width=1)
    for i, line in enumerate(('THE ARCHIVE NAMES', 'A FORMAT.', '', 'THE REGISTRY, NOT', 'THE ARCHIVE, CHOOSES', 'THE CODE THAT RUNS.')):
        cv.text(58, 478 + i * 21, line, PALE if i < 2 else AMBER, 13, 'lm')
    cv.rect(20, 668, 1260, 690, fill=(12, 10, 8), outline=DIM, width=1)
    text = '> read header, check lengths and checksum before allocating anything'
    if t > 1.4:
        text = '> look the format name up in the fixed table'
    if locked:
        text = '> one route found: decode. an unknown name is rejected, never imported'
    cv.text(30, 679, text, PALE, 10.5, 'lm')


def end_scene(cv, cases, t):
    backdrop(cv, t, 'SUMMARY')
    cv.text(640, 110, 'TWO INPUTS, TWO DIFFERENT WINNERS', PALE, 26, 'mm')
    for i, case in enumerate(cases):
        k = ease((t - 0.4 - i * 0.7) / 0.5)
        y0 = 170 + i * 200
        cv.chamfer(110, y0, 1170, y0 + 170, cut=18, fill=(10, 12, 14), outline=mix(BG, GREEN, k), width=2)
        w = case['winner']
        raw_bytes = case['positions'] * 12
        cv.text(140, y0 + 34, case['tag'] + ': ' + case['title'], mix(BG, AMBER, k), 15, 'lm')
        cv.text(140, y0 + 78, w['name'], mix(BG, GREEN, k), 26, 'lm')
        cv.text(140, y0 + 124, '%d CANDIDATES TRIED, %d PASSED THE AUDIT' % (
            len(case['cands']), sum(c['status'] == 'pass' for c in case['cands'])), mix(BG, DIM, k), 11, 'lm')
        cv.text(1140, y0 + 40, '%.2f MB RAW' % (raw_bytes / 1e6), mix(BG, DIM, k), 13, 'rm')
        cv.text(1140, y0 + 80, '%.3f MB' % (w['bytes'] / 1e6), mix(BG, PALE, k), 28, 'rm')
        cv.text(1140, y0 + 124, '%.2f BITS PER POSITION' % (8 * w['bytes'] / case['positions']), mix(BG, CYAN, k), 13, 'rm')
    k = ease((t - 2.2) / 0.6)
    cv.text(640, 600, 'NO SINGLE ENCODER WINS. THE LOOP MEASURES, AND KEEPS WHAT PASSES.', mix(BG, AMBER, k), 14, 'mm')
    cv.text(640, 630, 'EVERY SIZE AND ERROR SHOWN WAS MEASURED; CANDIDATE TIMES ARE STRETCHED FOR VIEWING', mix(BG, DIM, k), 10, 'mm')


def main():
    data = json.load(open(sys.argv[1]))
    points = np.load(sys.argv[2])
    sys.path.insert(0, '/media/disk2/repos/trajectory-encoder-agent')
    from trajectory_common.archive_registry import decoder_routes

    routes = list(decoder_routes())
    mesh = build_case(data['mesh'], 'mesh')
    observed = build_case(data['observed'], 'observed')
    scenes = [
        (4.6, lambda cv, t: title_scene(cv, t)),
        (mesh['end'], lambda cv, t: selection_scene(cv, mesh, points['mesh'], points['mesh_valid'], t, (0, 2))),
        (7.0, lambda cv, t: route_scene(cv, mesh, routes, t)),
        (observed['end'], lambda cv, t: selection_scene(cv, observed, points['observed'], points['observed_valid'], t, (1, 2))),
        (6.0, lambda cv, t: end_scene(cv, [mesh, observed], t)),
    ]
    total = sum(d for d, _ in scenes)

    def render(time):
        cv = Canvas()
        start = 0.0
        for duration, draw in scenes:
            if time < start + duration or (duration, draw) == scenes[-1]:
                local = time - start
                draw(cv, local)
                image = cv.frame()
                fade = min(1.0, local / 0.35, (duration - local) / 0.3 + 0.0)
                if fade < 1 and not (draw is scenes[-1][1] and local > 1):
                    image = Image.blend(Image.new('RGB', image.size, BG), image, max(0.0, fade))
                return image
            start += duration

    if len(sys.argv) > 4 and sys.argv[4] == '--frame':
        for stamp, out in zip(sys.argv[5::2], sys.argv[6::2]):
            render(float(stamp)).save(out)
        print('total seconds', round(total, 1))
        return
    command = [FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
               '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', sys.argv[3]]
    pipe = subprocess.Popen(command, stdin=subprocess.PIPE)
    frames = int(total * FPS)
    for index in range(frames):
        pipe.stdin.write(render(index / FPS).tobytes())
    pipe.stdin.close()
    pipe.wait()
    print('wrote', sys.argv[3], frames, 'frames', round(total, 1), 's')


if __name__ == '__main__':
    main()

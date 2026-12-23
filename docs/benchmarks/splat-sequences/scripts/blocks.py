#!/usr/bin/env python
"""The complete file size of every block length a selection measured, from the run summaries.

Reads runs/half-pixel/*.json and runs/base-colour/*.json (the summary.json that `trajectory compress
--scope splats` wrote beside each .tgs) and writes blocks.csv: one row per scene with the bytes of each
candidate on record (empty where the job named one candidate) and the one selected.

    python scripts/blocks.py      # from docs/benchmarks/splat-sequences
"""

import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = []
for batch in ('half-pixel', 'base-colour'):
    for path in sorted(glob.glob(os.path.join(HERE, 'runs', batch, '*.json'))):
        s = json.load(open(path))
        dataset, field, scene = os.path.basename(path)[:-5].split('__')
        c = s['candidates']
        rows.append(dict(batch=batch, scene='%s__%s/%s' % (dataset, field, scene),
                         blocks30=c.get('blocks30', ''), blocks60=c.get('blocks60', ''),
                         selected=s['selected'], total=s['storage']['total']))
with open(os.path.join(HERE, 'blocks.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

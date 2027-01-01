"""Paired report from compact JSON files. No weights or curves required."""
import json
from pathlib import Path
import numpy as np


def read(path):
    def load(name):
        return json.loads((path/(name+'.json')).read_text())

    cfg,e,stress = map(load,['config','eval','stress'])
    assert cfg['steps']==3000 and cfg['size']==256 and cfg['lr']==.003
    assert path.name == f"{cfg['name']}-{cfg['seed']}"
    assert e['offset']==200000 and e['n']==4096
    row = dict(seen=e['seen4']['acc'],new=e['new4']['acc'],
               both=e['new4']['both'],extra=e['new4']['extra'],
               select=e['new4']['select'], **stress)
    if cfg['name']=='norm':
        probe = load('intervention')
        assert abs(probe.pop('clean') - row['new']) < .001
        row.update(probe)
    return row


if __name__ == '__main__':
    root = Path('confirm')
    seeds = range(101,111)
    def table(name):
        rows = [read(root/f'{name}-{s}') for s in seeds]
        return {k:100*np.array([r[k] for r in rows]) for k in rows[0]}

    norm,gru = table('norm'),table('gru')
    print('seed  norm   gru    gap (percentage points)')
    for i,seed in enumerate(seeds):
        a,b = norm['new'][i],gru['new'][i]
        print(f'{seed} {a:7.3f} {b:7.3f} {a-b:+7.3f}')

    def summary(v):
        return f'{v.mean():6.2f} ± {v.std(ddof=1):5.2f}'

    print('metric                norm             gru              paired gap')
    for key,v in norm.items():
        tail = f'{summary(gru[key])}    {summary(v-gru[key])}' if key in gru else ''
        print(f'{key:20} {summary(v)}    {tail}')


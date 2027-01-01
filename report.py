"""Aggregate independent training seeds, keeping test cases paired."""
import json
import sys
from pathlib import Path
import numpy as np


def summarize(path):
    cfg = json.loads((path/'config.json').read_text())
    e = json.loads((path/'eval.json').read_text())
    curve = np.loadtxt(path/'curve.csv',delimiter=',',skiprows=1) if (path/'curve.csv').exists() else None
    if curve is not None:
        assert np.isfinite(curve).all()
    result = dict(params=cfg['params'], seconds=cfg['seconds'],
                  MiB=cfg.get('peak_bytes',0)/2**20, ms=e['batch_ms'])
    if curve is not None:
        result.update(
                  last100=100*curve[-100:,1].mean(), clipped=100*(curve[:,2]>1).mean())
    for key in ['seen1','seen2','seen3','seen4','new2','new3','new4']:
        result[key] = 100*e[key]['acc']
    for metric in e['new4']:
        if metric != 'acc':
            result[metric] = 100*e['new4'][metric]
    return result


if __name__ == '__main__':
    root = Path(sys.argv[1] if len(sys.argv)>1 else 'runs')
    rows = {p.parent.name:summarize(p.parent) for p in sorted(root.glob('*/eval.json'))}
    if not all('last100' in r for r in rows.values()):
        for r in rows.values():
            r.pop('last100',None)
            r.pop('clipped',None)
    print('metric',*sorted(set(k.split('-')[0] for k in rows)),sep='\t')
    for key in next(iter(rows.values())):
        cells = []
        for model in sorted(set(k.split('-')[0] for k in rows)):
            v = [r[key] for k,r in rows.items() if k.startswith(model+'-')]
            cells.append(f'{np.mean(v):.2f} +/- {np.std(v,ddof=1):.2f}' if len(v)>1 else f'{v[0]:.2f}')
        print(key,*cells,sep='\t')



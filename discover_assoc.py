"""Paired associativity constraint and completely new replication seeds."""
from discover_neural import ROOT,fit
from pathlib import Path
import numpy as np
import torch
import json
import sys


def report(seeds,world,kind,aux):
    root = Path('discovery_assoc') if aux else ROOT
    rows = []
    for s in seeds:
        if '--train' in sys.argv:
            fit(s,world,kind,aux)
        rows.append(json.loads((root/f'{world}-{kind}-{s}'/'result.json').read_text()))
    print(seeds.start,world,kind,aux,round(np.mean([r['seconds'] for r in rows]),3),
          sum(r['known'] for r in rows),sum(r['known']==96 for r in rows),
          sum(r.get('direct',{}).get('pairs',0) for r in rows),
          sum(r['graph']['pairs'] for r in rows),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for seeds in (range(21001,21006),range(22001,22006)):
        for world in ('original','mixed','generated'):
            for kind in ('lookup','shared','expert'):
                for aux in (False,True):
                    report(seeds,world,kind,aux)


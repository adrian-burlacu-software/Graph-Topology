"""Paired discrete consistency intervention."""
import json
import sys
import torch
from pathlib import Path
from discover_neural import fit

if __name__=='__main__':
    torch.set_num_threads(1)
    for start in (21001,22001):
        for world in ('mixed','original','generated'):
            for kind in ('lookup','shared','expert'):
                rows = []
                for s in range(start,start+5):
                    if '--train' in sys.argv:
                        fit(s,world,kind,discrete=True)
                    file = Path('discovery_discrete')/f'{world}-{kind}-{s}'/'result.json'
                    rows.append(json.loads(file.read_text()))
                print(start,world,kind,sum(r['unique'] for r in rows),
                      sum(r['known'] for r in rows),sum(r['known']==96 for r in rows),
                      sum(r.get('direct',{}).get('pairs',0) for r in rows),
                      sum(r['graph']['pairs'] for r in rows),flush=True)


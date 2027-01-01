"""Audit only saved question IDs. No information flows back to fitting."""
from itertools import product
from pathlib import Path
import json
import numpy as np
import torch
from choose import candidates
from futures import observe
from online import SEEDS


def separation():
    sets = torch.zeros(64,3,3,dtype=torch.long)
    sets[:,:,1] = torch.arange(3)
    sets[:,:,2] = torch.tensor(list(product(range(4),repeat=3)))
    answers = observe(sets,candidates())
    return {ids:len(answers[:,ids].unique(dim=0))
            for ids in product(range(4),range(4,8),range(8,12))}


if __name__=='__main__':
    sizes = separation()
    print('Fully separating triples in candidate set',sum(n==64 for n in sizes.values()),'of',len(sizes))
    for mode in ('learn3','rand3'):
        hits = []
        for seed in SEEDS:
            file = Path('futures')/mode/f'two-{seed}'/'policy.json'
            if not file.exists():
                continue
            rows = json.loads(file.read_text())
            assert [r['step'] for r in rows]==list(range(1000,4000,100))
            values = [sizes[tuple(r['ids'])] for r in rows]
            hits.append(values.count(64))
            print(mode,seed,hits[-1],'of 30 fully separating, unique triples',
                  len(set(tuple(r['ids']) for r in rows)))
        if hits:
            print(mode,'mean percent',round(100*np.mean(hits)/30,2))


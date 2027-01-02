"""More observations in the same worlds. No weight updates."""
import json
import numpy as np
import torch
from context_compete import ARMS,SEEDS,load,bank
from context_eval import KINDS,episode,unique
from context_train import ROOT,frozen,DEVICE
from context_selector import quartet,score

COUNTS = (16,32,48,60)


def audit():
    tables = [bank()[0]]+[episode(k,99000+i,4096)[0] for i,k in enumerate(KINDS)]
    y = np.vstack(tables)
    assert len(unique(y,True))==len(y)


def run(arms,seeds,loader):
    tests = {n:quartet(101001,2048,True,count=n) for n in COUNTS}
    for k in arms:
        rows = []
        for s in seeds:
            m = loader(k,s)
            row = {}
            for n,b in tests.items():
                m.pairs = torch.triu_indices(n,n,1,device=DEVICE)
                row[n] = score(m,b)
            (ROOT/f'{k}-{s}'/'scaling.json').write_text(json.dumps(row,indent=2))
            rows.append(row)
        print(k,np.round([[100*np.mean([r[n][f]/r[n]['n']/d for r in rows])
                      for f,d in zip(('correct','exact','selector','dummy'),(4,1,2,2))]
                      for n in COUNTS],2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    audit()
    run(ARMS,SEEDS,load)
    run(('ctxlearn','ctxfixed'),(2601,2602,2603),frozen)


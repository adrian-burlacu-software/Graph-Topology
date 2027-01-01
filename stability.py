"""Resume a matched comparison without overwriting existing checkpoints."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from futures import runner,bank,predict,signatures,pair_variance
from future_eval import score,source
from future_audit import audit
from linked import training_batch
from memory_run import train
from reuse_eval import paths

MODES = ('plain','nine','ramp')
SEEDS = range(601,606)


def weight(i):
    return min(1.,max(0.,(i-1999)/500))


def delayed():
    context = {}
    def batch(rng,n,i):
        context['i'] = i
        return training_batch(rng,n,i)

    def loss(model,x,y,mode):
        states = model.trajectory(x)
        z = model.out(states[:,-1])
        value = torch.nn.functional.cross_entropy(z,y)
        i = context['i']
        if weight(i):
            h = torch.cat([states[:,2],states[:,-2]])
            ids = signatures(predict(model,h,bank(i).to(x.device)),'nine')
            value = value + weight(i)*pair_variance(h,ids)
        return z,y,value
    return batch,loss


def run():
    torch.set_num_threads(2)
    cases = dict(heldout=paths(seed=961600),arbitrary=paths(seed=961601,random_edges=True))
    for seed in SEEDS:
        for mode in MODES:
            folder = source(mode,seed)
            if not (folder/'model.pt').exists():
                batch,obj = {'plain':lambda:(training_batch,None),
                             'nine':lambda:runner('nine'),'ramp':delayed}[mode]()
                train('two',seed,folder.parent,4000,.006,batch,obj,mode)
            out = Path('future_results')/f'{mode}-{seed}.json'
            if not out.exists():
                score(mode,seed,cases,stress_seed=961700)
            target = folder/'audit.json'
            if not target.exists():
                target.write_text(json.dumps(audit(mode,seed,110000),indent=2))


def report():
    print('mode seed | five | arbitrary | 64 | 128 | precision | recall | seconds')
    for mode in MODES:
        rows = []
        for seed in SEEDS:
            folder = source(mode,seed)
            if not (folder/'audit.json').exists():
                continue
            r = json.loads((Path('future_results')/f'{mode}-{seed}.json').read_text())
            a = json.loads((folder/'audit.json').read_text())
            cfg = json.loads((folder/'config.json').read_text())
            row = [100*v for v in (r['heldout']['all_five'],r['arbitrary']['all_five'],
                                   r['64'],r['128'],a['precision'],a['recall'])]+[cfg['seconds']]
            print(mode,seed,np.round(row,2))
            rows.append(row)
        if len(rows)==len(SEEDS):
            x = np.array(rows)
            print('mean',x.mean(0).round(2),'sd',x.std(0,ddof=1).round(2),'min',x.min(0).round(2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true')
    if parser.parse_args().train:
        run()
    report()

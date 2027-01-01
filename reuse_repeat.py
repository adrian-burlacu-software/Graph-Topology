"""Replication on fresh training seeds and independent five-path samples."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from reuse import batch, objective
from memory_run import train
from models import build
from linked_eval import score
from equal_paths import equal_paths
from reuse_eval import measure,paths


def run():
    cases = dict(heldout=paths(seed=914200),familiar=paths(seed=914201,novel=False),
                 arbitrary=paths(seed=914202,random_edges=True),fixed=equal_paths())
    for seed in range(401,404):
        for mode in ('plain','aligned'):
            root = Path('repeat_paths')/mode
            folder = root/f'two-{seed}'
            train('two',seed,root,4000,.006,batch,objective,mode)
            score(folder)
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model = build('two')
            model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
            model.to(device).eval()
            stats = {k:measure(model,device,case) for k,case in cases.items()}
            stats['fixed']['all_four'] = stats['fixed'].pop('all_five')
            (folder/'reuse.json').write_text(json.dumps(stats,indent=2))
            print(mode,seed,stats['heldout']['all_five'],flush=True)


def report():
    for mode in ('plain','aligned'):
        data = []
        for seed in range(401,404):
            folder = Path('repeat_paths')/mode/f'two-{seed}'
            h = json.loads((folder/'reuse.json').read_text())
            e = json.loads((folder/'eval.json').read_text())
            data.append([h['heldout']['all_five'],h['heldout']['agreement'],
                         h['arbitrary']['all_five'],h['fixed']['all_four'],
                         e['new']['complete'],e['uniform16']['complete']])
        a = np.array(data)*100
        print(mode,'five, agreement, arbitrary, four, linked, 16 links')
        print(a.round(2))
        print('mean',a.mean(0).round(2),'sd',a.std(0,ddof=1).round(2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true')
    if parser.parse_args().train:
        run()
    report()


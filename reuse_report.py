"""Paired seed summaries from the small JSON results. No checkpoints required."""
from pathlib import Path
import json
import numpy as np


def read(folder,model,seed):
    root = Path(folder)/f'{model}-{seed}'
    def load(file):
        return json.loads((root/(file+'.json')).read_text())

    cfg,original,paths,equal = map(load,['config','eval','reuse','equal'])
    assert cfg['seed']==seed and cfg['name']==model
    assert cfg['lr']==.006 and cfg['steps']==4000 and cfg['batch']==256
    h = paths['heldout']
    return np.array([h['all_five'],h['agreement'],h['mean_complete'],h['path_fraction'],
                     paths['arbitrary']['all_five'],equal['all_four'],
                     original['new']['complete'],original['seen']['complete'],
                     original['uniform16']['complete']])*100


def report():
    print('All scores in percent. Differences are percentage points.')
    print('Five | Agreement | Mean | Path variance fraction | Arbitrary | Four | Linked | Seen | 16 links')
    for model in ('signed','gru','two'):
        control = 'plain' if model=='two' else 'links'
        tables = {}
        for folder in ([control,'aligned'] if model=='two' else [control,'writes','aligned']):
            a = np.stack([read(folder,model,seed) for seed in range(301,304)])
            tables[folder] = a
            print(model,folder,'seeds',np.round(a[:,0],2))
            print(' | '.join(f'{v.mean():.2f} +/- {v.std(ddof=1):.2f}' for v in a.T))
        delta = tables['aligned'] - tables[control]
        print('Paired alignment change:',np.round(delta[:,0],2),
              'mean',round(delta[:,0].mean(),2))


if __name__=='__main__':
    report()


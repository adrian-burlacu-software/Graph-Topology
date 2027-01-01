"""Learn a three-question set during training. Resume from completed seeds."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from linked import training_batch
from futures import predict,encode,pair_variance
from choose import candidates,fit,random_policy
from memory_run import train
from future_eval import score,source
from reuse_eval import paths

SEEDS = range(601,606)
ARMS = ('learn3','rand3','nine')


def make_runner():
    pool = candidates()
    state = {}
    log = []

    def batch(rng,n,i):
        state['i'] = i
        return training_batch(rng,n,i)

    def loss(model,x,y,mode):
        h = model.trajectory(x)
        z = model.out(h[:,-1])
        value = torch.nn.functional.cross_entropy(z,y)
        i = state['i']
        if i>=1000:
            memory = torch.cat([h[:,2],h[:,-2]])
            if i%100==0:
                answers = predict(model,memory,pool.to(x.device))
                policies = fit(answers.cpu().numpy())
                policy = policies['static'] if mode=='learn3' else random_policy(i)
                ids = [row[0] for row in policy]
                state['questions'] = pool[ids].to(x.device)
                log.append(dict(step=i,ids=ids))
            groups = encode(predict(model,memory,state['questions']))
            value = value+pair_variance(memory,groups)
        return z,y,value
    return batch,loss,log


def run():
    torch.set_num_threads(2)
    cases = dict(heldout=paths(seed=961600),arbitrary=paths(seed=961601,random_edges=True))
    for seed in SEEDS:
        for mode in ARMS:
            folder = source(mode,seed)
            if not (folder/'model.pt').exists() or (mode!='nine' and not (folder/'policy.json').exists()):
                if mode=='nine':
                    from futures import runner
                    fn,obj = runner('nine')
                    train('two',seed,folder.parent,4000,.006,fn,obj,mode)
                else:
                    fn,obj,log = make_runner()
                    train('two',seed,folder.parent,4000,.006,fn,obj,mode)
                    (folder/'policy.json').write_text(json.dumps(log,indent=2))
            if not (Path('future_results')/f'{mode}-{seed}.json').exists():
                score(mode,seed,cases,stress_seed=961700)


def report():
    print('mode seed | five arbitrary 64 128 seconds')
    for mode in ARMS:
        data = []
        for seed in SEEDS:
            file = Path('future_results')/f'{mode}-{seed}.json'
            if not file.exists():
                continue
            r = json.loads(file.read_text())
            cfg = json.loads((source(mode,seed)/'config.json').read_text())
            assert cfg['steps']==4000 and cfg['lr']==.006 and cfg['batch']==256
            row = [100*v for v in (r['heldout']['all_five'],r['arbitrary']['all_five'],r['64'],r['128'])]+[cfg['seconds']]
            print(mode,seed,np.round(row,2))
            data.append(row)
        if len(data)==len(SEEDS):
            a = np.array(data)
            print('mean',a.mean(0).round(2),'sd',a.std(0,ddof=1).round(2),'min',a.min(0).round(2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true')
    if parser.parse_args().train:
        run()
    report()

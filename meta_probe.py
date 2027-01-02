"""Preserve support locations and label counts within every query-distance shell."""
import json
import sys
import torch
import numpy as np
from meta_strict import clean,ROOT
from meta_gate import ARMS,load,SEEDS,episodes
from meta_eval import measure


def shuffle(x,y,q,seed,within):
    rng = torch.Generator(device=x.device).manual_seed(seed)
    distance = (x!=q[:,None]).sum(-1)
    groups = distance if within else torch.zeros_like(distance)
    order = groups.argsort(1)
    randomized = (groups+torch.rand(groups.shape,device=x.device,generator=rng)).argsort(1)
    return torch.empty_like(y).scatter_(1,order,y.gather(1,randomized))


@torch.inference_mode()
def probe(net,e,seed):
    x,y,_ = e
    q = x[:,32:].reshape(-1,6)
    labels = y[:,32:].flatten()
    obs = x[:,:32].repeat_interleave(32,0)
    answers = y[:,:32].repeat_interleave(32,0)
    stats = {}
    for mode in ('true','shell','random'):
        support = answers if mode=='true' else shuffle(obs,answers,q,seed,mode=='shell')
        p = torch.cat([net(a,b,c) for a,b,c in zip(obs.split(1024),support.split(1024),q.split(1024))])
        stats[mode] = ((p>=0)==(labels>0)).view(-1,32).sum(1).tolist()
    for k in (8,16,48,56):
        stats[str(k)] = measure(net,e,k,'normal')['correct']
    return stats


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--score' in sys.argv:
        _,tests,_ = clean()
        for s in SEEDS:
            folder = ROOT/str(s)
            file = folder/'probe.json'
            if file.exists():
                continue
            saved = json.loads((folder/'result.json').read_text())
            result = {}
            for k in ARMS:
                net = load(k,s)
                result[k] = {}
                for i,(name,bank) in enumerate(tests.items()):
                    result[k][name] = probe(net,episodes(bank,34000+i),35000+i)
                    assert result[k][name]['true']==saved[name]['scores'][k]
            file.write_text(json.dumps(result,separators=(',',':')))
    rows = [json.loads((ROOT/str(s)/'probe.json').read_text()) for s in SEEDS]
    for k in ARMS:
        for name in rows[0][k]:
            rates,whole = [],[]
            for label in ('8','16','true','48','56','shell','random'):
                arr = np.array([r[k][name][label] for r in rows])
                n = 64-int(label) if label.isdigit() else 32
                rates.append(arr.mean()/n)
                whole.append((arr==n).mean())
            print(k,name,np.round(np.array(rates)*100,2),np.round(np.array(whole)[2:5]*100,2))


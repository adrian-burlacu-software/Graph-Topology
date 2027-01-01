"""Re-evaluate saved local weights against generator truth, without the fit solver."""
from pathlib import Path
import json
import numpy as np
import torch
from discover_neural import Neural
from discover_eval import world,ROOT
from discover_stress import generated
from discover_graph import learn_graph
from discover_symmetry import predict
from discover_transfer import score_predictions
from discover_constraints import constrain


def truth(s,kind):
    rng = np.random.default_rng(s+178)
    if kind=='generated':
        (_,_,seen),held = generated(s)
    else:
        (_,_,seen),(_,_,held) = world(s,rng.permutation(3),kind)
    codec = rng.permutation(8)
    def relabel(d):
        return {key:codec[m[codec.argsort()]] for key,m in d.items()}
    return relabel(seen),relabel(held)


@torch.inference_mode()
def verify(base,kind,arm,s):
    seen,held = truth(s,kind)
    cues = np.array(sorted(seen))
    correct = np.stack([seen[tuple(c)] for c in cues])
    known_pairs = correct[:,correct].transpose(1,0,2)
    folder = Path(base)/f'{kind}-{arm}-{s}'
    result = json.loads((folder/'result.json').read_text())
    model = Neural(arm)
    model.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
    p = model(torch.tensor(cues).float())
    maps = p.argmax(-1).numpy()
    assert result['known']==int((maps==correct).sum())
    assert result['ff']==int(((p[:,None]@p[None,:]).argmax(-1).numpy()==known_pairs).sum())
    assert result['hard']==int((maps[:,maps].transpose(1,0,2)==known_pairs).sum())
    if base=='discovery_discrete':
        mask = constrain(known_pairs)
        assert np.all(mask.sum(2)==1) and np.array_equal(mask.argmax(2),correct)
    if arm!='lookup':
        direct = model(torch.tensor(np.array(list(held))).float()).argmax(-1).numpy()
        assert result['direct']==score_predictions(held,dict(zip(held,direct)))
    rules = learn_graph(cues,maps,True)
    audit = score_predictions(held,{key:predict(rules,key) for key in held})
    assert result['graph']==audit
    return float(p.amax(-1).mean())


if __name__=='__main__':
    torch.set_num_threads(1)
    if not __debug__:
        raise RuntimeError('Assertions required')
    results = {}
    for base in ('discovery_neural','discovery_assoc','discovery_discrete'):
        values = {}
        for kind in ('original','mixed','generated'):
            for arm in ('lookup','shared','expert'):
                for s in (*range(21001,21006),*range(22001,22006)):
                    values[f'{kind}-{arm}-{s}'] = verify(base,kind,arm,s)
        results[base] = values
        print(base,len(values),'verified',flush=True)
    file = ROOT/'verified_confidence.json'
    if not file.exists():
        file.write_text(json.dumps(results,indent=2))


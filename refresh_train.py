"""Train fresh matched checkpoints. Both inference arms use identical weights."""
from online import make_runner,train,source
from pathlib import Path
import torch
import json

if __name__=='__main__':
    torch.set_num_threads(2)
    for seed in (701,702,703):
        folder = source('learn3',seed)
        if (folder/'model.pt').exists() and (folder/'policy.json').exists():
            continue
        batch,loss,log = make_runner()
        train('two',seed,folder.parent,4000,.006,batch,loss,'learn3')
        (folder/'policy.json').write_text(json.dumps(log,indent=2))


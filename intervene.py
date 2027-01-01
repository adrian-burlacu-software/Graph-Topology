"""Path-specific inference interventions on learned signed models."""
import json
from pathlib import Path
import torch
from evaluate import cases
from models import build
from task import TABLE


def replay_edited(x,mask):
    tokens = x.clone()
    tokens[:,:,2][mask] ^= 1
    relevant = tokens[:,:,0]==tokens[:,:,1]
    ops = tokens[:,:,2][relevant].reshape(len(x),6)
    target = ops[:,1]-4
    for op in ops[:,2:].T:
        target = torch.as_tensor(TABLE)[op,target]
    return target


def intervene(model,x,mask,part):
    # Swap the event's opcode within its family, preserving both addresses.
    other = x.clone()
    other[:,:,2] ^= 1

    def replace(module, args, z):
        donor = module[2](module[1](module[0](model.features(other))))
        edited = z.clone()
        edited[...,part] = torch.where(mask[...,None],donor[...,part],z[...,part])
        return edited

    handle = model.rules.register_forward_hook(replace)
    try:
        return model(x)
    finally:
        handle.remove()


@torch.no_grad()
def probe(path):
    model = build(path.name.split('-')[0])
    model.load_state_dict(torch.load(path/'model.pt', map_location='cpu',weights_only=True))
    model.eval()
    x,y,*_ = cases(4,True,4096,offset=200000)
    same = x[:,:,0] == x[:,:,1]
    masks = dict(correction=same & (same.cumsum(1)==2),
                 operations=same & (x[:,:,2]<4),noise=~same)
    result = {'clean':(model(x).argmax(1)==y).float().mean().item()}
    handle = model.rules.register_forward_hook(lambda module,args,z: torch.cat([torch.zeros_like(z[...,:144]),z[...,144:]],-1))
    try:
        result['zero_matrix'] = (model(x).argmax(1)==y).float().mean().item()
    finally:
        handle.remove()
    for key, mask in masks.items():
        edited_target = replay_edited(x,mask)
        for label, part in [('matrix',slice(0,144)), ('bias',slice(144,None))]:
            pred = intervene(model,x,mask,part).argmax(1)
            result[key+'_'+label] = (pred==y).float().mean().item()
            if label == 'matrix':
                result[key+'_edited'] = (pred==edited_target).float().mean().item()
    (path/'intervention.json').write_text(json.dumps(result,indent=2))


if __name__ == '__main__':
    torch.set_num_threads(2)
    import sys
    root = Path(sys.argv[1] if len(sys.argv)>1 else 'confirm')
    for p in sorted([*root.glob('norm-*/model.pt'), *root.glob('signed-*/model.pt')]):
        probe(p.parent)





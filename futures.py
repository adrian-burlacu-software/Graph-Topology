"""Group histories by their consequences. The self variant gets one answer only."""
from pathlib import Path
import argparse
import numpy as np
import torch
from linked import training_batch
from memory_run import train
from reuse import variance


def questions(step):
    # A separate generator preserves the exact original training streams.
    rng = np.random.default_rng(706000+step)
    probes = []
    for dst in range(3):
        a,b = rng.permutation([k for k in range(3) if k!=dst])
        probes.append([[a,b,4],[b,dst,rng.integers(4,6)],[0,dst,7]])
    return torch.tensor(probes,dtype=torch.long)


def encode(answers):
    return answers[:,0]*16+answers[:,1]*4+answers[:,2]


@torch.no_grad()
def predict(model,h,probes):
    # Three independent futures, sharing the same current hidden vectors.
    rules = model.rules(model.features(probes))
    state = h.detach().unsqueeze(0).expand(len(probes),-1,-1)
    for z in rules.unbind(1):
        m = z[:,:288].reshape(-1,12,24)
        u = (torch.bmm(state,m)+z[:,None,288:]).tanh()
        state = (state+model.mix(u)).tanh()
    return model.out(state).argmax(-1).T


def observe(histories,probes):
    """External task environment: return only the three requested answers."""
    n = len(histories)
    rows = np.arange(n)
    tape = histories.numpy()
    registers = np.zeros((n,3),dtype=np.int64)
    for src,dst,op in tape[:,:3].transpose(1,2,0):
        registers[rows,dst] = op
    for src,dst,op in tape[:,3:].transpose(1,2,0):
        mask = np.where(op==5,2,1)
        registers[rows,dst] ^= np.where(registers[rows,src]&mask,np.where(op==4,1,2),0)
    answers = []
    for future in probes.tolist():
        env = registers.copy()
        for src,dst,op in future[:-1]:
            env[:,dst] ^= np.where(env[:,src] & (2 if op==5 else 1),1 if op==4 else 2,0)
        answers.append(env[:,future[-1][1]])
    return torch.from_numpy(np.stack(answers,1))


def bank(step):
    return torch.cat([questions(step+offset) for offset in (0,10000,20000)])


def signatures(answers,mode):
    if mode=='nine':
        # Pack nine base-four answers into one exact integer, without a
        # lookup table for all possible signatures.
        return (answers * (4**torch.arange(9,device=answers.device))).sum(1)
    if mode=='select':
        candidates = answers.reshape(-1,3,3)
        codes = 16*candidates[:,:,0]+4*candidates[:,:,1]+candidates[:,:,2]
        counts = (codes[:,:,None]==torch.arange(64,device=answers.device)).sum(0)
        # Fewest pairs of histories assigned the same predicted signature.
        chosen = counts.square().sum(1).argmin().view(1)
        return codes.index_select(1,chosen).flatten()
    return encode(answers)


def pair_variance(h,ids):
    same = (ids[:,None]==ids[None,:]).to(h.dtype)
    center = (same @ h)/same.sum(1,keepdim=True)
    return (h-center).square().mean()


def runner(mode):
    context = {}

    def batch(rng,n,i):
        x,y = training_batch(rng,n,i)
        context['step'] = i
        context['probes'] = bank(i) if mode in ('nine','select') else questions(i)
        if i>=1000 and mode=='observed':
            ids = [encode(observe(history,context['probes'])) for history in (x[:,:3],x[:,:-1])]
            return x,torch.stack([y,*ids],1)
        return x,y

    def objective(model,x,y,variant):
        states = model.trajectory(x)
        z = model.out(states[:,-1])
        target = y if y.ndim==1 else y[:,0]
        loss = torch.nn.functional.cross_entropy(z,target)
        if context['step']>=1000:
            h = torch.cat([states[:,2],states[:,-2]])
            if variant=='observed':
                ids = torch.cat([y[:,1],y[:,2]])
            else:
                ids = signatures(predict(model,h,context['probes'].to(x.device)),variant)
            loss = loss + (pair_variance(h,ids) if variant=='nine' else variance(h,ids))
        return z,target,loss
    return batch,objective


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--modes',nargs='+',choices=['self','observed','nine','select'],default=['self','observed'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[401,402,403])
    args = parser.parse_args()
    for mode in args.modes:
        for seed in args.seeds:
            batch,objective = runner(mode)
            train('two',seed,Path('futures')/mode,4000,.006,batch,objective,mode)



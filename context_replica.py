"""Fresh backbone replication and learned identity initialization."""
import json
import torch
from context_order import tables,train,build,stream,load
from context_align import ROOT,data,make,cache,fit,evaluate,Align,DEVICE

SEEDS = (3301,3302,3303)
ARMS = ('identity','discover','given','static')


def main():
    y = tables()
    x,labels,q,t = data()
    tests = {n:make(122000,2048,n) for n in (48,60,63)}
    for s in SEEDS:
        train('ordered',s,y,builder=build,sampler=lambda *args:stream('ordered',*args))
        m = load('ordered',s)
        file = ROOT/f'ordered-{s}'/'replica.json'
        if file.exists():
            continue
        args = cache(m,x,labels,q)
        models = {k:fit(k,s,args,t) for k in ARMS}
        reset = Align('static').to(DEVICE)
        reset.net.load_state_dict(models['identity'].net.state_dict())
        models['reset'] = reset.eval()
        row = {n:evaluate(m,models,b) for n,b in tests.items()}
        row['matrix'] = {k:models[k].matrix.tolist() for k in ('identity','discover')}
        file.write_text(json.dumps(row,indent=2))
        print(s,row['matrix'],[(n,[r['both'] for r in row[n].values()]) for n in tests],flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()


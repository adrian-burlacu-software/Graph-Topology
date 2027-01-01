import unittest
import numpy as np
import torch
from evaluate import cases
from task import batch
from models import build


def replay(sequence):
    value = None
    for q,k,op in sequence.tolist():
        if q != k:
            continue
        if op >= 4:
            value = op-4
        elif op == 0 or (op == 2 and value & 2):
            value ^= 1
        elif op == 1 or (op == 3 and value & 1):
            value ^= 2
    return value


class Tests(unittest.TestCase):
    def test_splits(self):
        for novel in (False, True):
            x,y,pos = batch(np.random.default_rng(42),512,4,novel=novel)
            codes = x[torch.arange(512)[:,None],pos,2].numpy()
            self.assertTrue(((np.diff(codes[:,2:],axis=1)%4==1).sum(1)==int(novel)).all())
            self.assertTrue((codes[:,0]!=codes[:,1]).all())
            self.assertEqual(set(codes[:,2:].flatten()),set(range(4)))

    def test_interventions(self):
        for d in range(1,5):
            x,y,c,t,s,r,l = cases(d,d>1,100)
            self.assertTrue((y!=t).all())
            for edited in (c,s):
                for seq in edited:
                    writes = seq[seq[:,0]==seq[:,1],2]
                    self.assertNotEqual(int(writes[0]),int(writes[1]))
            for inputs,labels in [(x,y),(c,t),(s,y),(r,y),(l,y)]:
                self.assertEqual(list(map(replay,inputs)),labels.tolist())

    def test_exhaustive(self):
        from stress import exhaustive
        x,y,count = exhaustive()
        self.assertEqual(len(x),9216)
        self.assertEqual(len(torch.unique(x,dim=0)),9216)
        self.assertEqual(torch.bincount(count).tolist(),[972*4,972*4,324*4,36*4])
        self.assertEqual(list(map(replay,x)),y.tolist())

    def test_intervention(self):
        from intervene import intervene, replay_edited
        model = build('norm')
        x = cases(4,True,32)[0]
        mask = x[:,:,0]==x[:,:,1]
        original = model(x)
        other = x.clone()
        other[:,:,2][mask] ^= 1
        self.assertEqual(list(map(replay,other)),replay_edited(x,mask).tolist())
        torch.testing.assert_close(intervene(model,x,mask,slice(None)),model(other))
        torch.testing.assert_close(model(x),original)

    def test_long_streams(self):
        from distance import streams
        for mode in (False,True):
            x,y = streams(32,mode)
            self.assertEqual(list(map(replay,x[:128])),y[:128].tolist())

    def test_gradients(self):
        x,y,_ = batch(np.random.default_rng(42),32,3)
        for name in ['norm','signed','sharpen','transformer','transition','overwrite','gated','gru']:
            model = build(name)
            out = model(x)
            self.assertEqual(out.shape,(32,4))
            torch.nn.functional.cross_entropy(out,y).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()








import unittest
import numpy as np
import torch
from linked import training_batch
from models import build
from reuse import batch, objective, variance
from test_linked import replay


class ReuseTests(unittest.TestCase):
    def test_convergence(self):
        from reuse_eval import paths
        from linked import HIDDEN
        for novel,random in [(True,False),(False,False),(True,True)]:
            histories,common,y = paths(128,novel=novel,random_edges=random)
            for x in histories:
                self.assertTrue(torch.equal(x[:,-3:],histories[0][:,-3:]))
                self.assertEqual(list(map(replay,x)),y.tolist())
                prefix = torch.cat([x[:,:-3],x[:,-1:]],1)
                self.assertEqual(list(map(replay,prefix)),common.tolist())
                for row in x:
                    ops = row[3:-1,2].tolist()
                    hits = [i for i,p in enumerate(zip(ops,ops[1:])) if p in HIDDEN]
                    self.assertEqual(hits,[len(ops)-2] if novel else [])
                    if not random:
                        self.assertTrue(torch.equal(row[3:-2,1],row[4:-1,0]))

    def test_fixed_length(self):
        from equal_paths import equal_paths
        from linked import HIDDEN
        histories,common,y = equal_paths()
        self.assertEqual(len(histories),4)
        self.assertEqual(len(y),4608)
        for x in histories:
            self.assertTrue(torch.equal(x[:,:3,1],histories[0][:,:3,1]))
            self.assertTrue(torch.equal(x[:,5:],histories[0][:,5:]))
            self.assertEqual(list(map(replay,x)),y.tolist())
            prefix = torch.cat([x[:,:5],x[:,-1:]],1)
            self.assertEqual(list(map(replay,prefix)),common.tolist())
            for row in x:
                ops = row[3:-1,2].tolist()
                self.assertEqual([i for i,p in enumerate(zip(ops,ops[1:])) if p in HIDDEN],[2])

    def test_random_graphs(self):
        from reuse_stress import streams
        x,y = streams(256,128,56)
        self.assertTrue((x[:,3:-1,0]!=x[:,3:-1,1]).all())
        self.assertEqual(list(map(replay,x)),y.tolist())

    def test_matched_training(self):
        for step in (0,501,1001,1503,3999):
            x,y = training_batch(np.random.default_rng(42),128,step)
            inputs,labels = batch(np.random.default_rng(42),128,step)
            self.assertTrue(torch.equal(x,inputs))
            self.assertTrue(torch.equal(y,labels[:,0]))
            for row,(_,start,finish) in zip(x,labels.tolist()):
                self.assertEqual(start,sum(int(op)*4**(2-int(dst)) for _,dst,op in row[:3]))
                self.assertEqual(finish,sum(v*4**(2-j) for j,v in enumerate(replay(row))))

    def test_no_inference_labels(self):
        x,y = batch(np.random.default_rng(42),32,2004)
        for name in ['signed','gru','two']:
            model = build(name)
            z,target,loss = objective(model,x,y,'aligned')
            torch.testing.assert_close(model(x),z)
            torch.testing.assert_close(z,objective(model,x,y.roll(1,0),'aligned')[0])
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_within_state_variance(self):
        h = torch.tensor([[0.],[2.],[10.],[10.]])
        self.assertAlmostEqual(variance(h,torch.tensor([0,0,1,1])).item(),.5)
        self.assertEqual(variance(h,torch.tensor([0,1,2,2])).item(),0.)






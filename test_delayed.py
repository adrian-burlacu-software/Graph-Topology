import unittest
import numpy as np
import torch
from delayed import streams, training_batch
from test_experiment import replay


class DelayedTests(unittest.TestCase):
    def test_histories(self):
        for split,depth in [('seen',0),('seen',4),('new',4),('uniform',16)]:
            x,y = streams(np.random.default_rng(42),128,depth,split,stale=4)
            self.assertTrue((x[:,:-1,0]==0).all())
            self.assertTrue((x[:,-1,0]==1).all())
            for q in range(3):
                events = x[:,:-1].clone()
                events[:,:,0] = q
                self.assertEqual(list(map(replay,events)),y[:,q].tolist())
                for row in events:
                    ops = row[row[:,1]==q,2]
                    self.assertTrue((ops[:len(ops)-depth]>=4).all())
                    self.assertEqual(int((ops<4).sum()),depth)
                    if depth and split!='uniform':
                        self.assertEqual(int((ops[-depth:].diff()%4==1).sum()),int(split=='new'))

    def test_queries_and_edits(self):
        from memory_eval import queries,edit
        x,y = streams(np.random.default_rng(42),128,4,'new',2)
        other,answer = edit(x,y)
        self.assertTrue(((other!=x).sum((1,2))==1).all())
        self.assertTrue(((y!=answer).sum(1)==1).all())
        for data,labels in [(x,y),(other,answer)]:
            triple = queries(data)
            self.assertTrue(torch.equal(triple[:,:-1],data[:,:-1].repeat_interleave(3,0)))
            events = triple[:,:-1].clone()
            events[:,:,0] = triple[:,-1,1,None]
            self.assertEqual(list(map(replay,events)),labels.flatten().tolist())

    def test_irregular(self):
        from irregular import irregular
        for rate in (0,.2,1):
            x,y = irregular(np.random.default_rng(41),128,48,rate)
            for q in range(3):
                events = x[:,:-1].clone()
                events[:,:,0] = q
                self.assertEqual(list(map(replay,events)),y[:,q].tolist())

    def test_reordering(self):
        from reorder import alternatives
        x,y = streams(np.random.default_rng(91),64,4,'new',2)
        grouped,renamed = alternatives(x)
        for data,labels in [(grouped,y),(renamed,y.roll(1,1))]:
            for q in range(3):
                events = data[:,:-1].clone()
                events[:,:,0] = q
                self.assertEqual(list(map(replay,events)),labels[:,q].tolist())

    def test_training(self):
        for i in [0,500,1304,2999]:
            x,y = training_batch(np.random.default_rng(80),64,i)
            events = x[:,:-1].clone()
            events[:,:,0] = x[:,-1,1,None]
            self.assertEqual(list(map(replay,events)),y.tolist())
            self.assertEqual(set(x[:,-1,1].tolist()),{0,1,2})





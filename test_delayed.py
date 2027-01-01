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

    def test_training(self):
        for i in [0,500,1304,2999]:
            x,y = training_batch(np.random.default_rng(80),64,i)
            events = x[:,:-1].clone()
            events[:,:,0] = x[:,-1,1,None]
            self.assertEqual(list(map(replay,events)),y.tolist())
            self.assertEqual(set(x[:,-1,1].tolist()),{0,1,2})


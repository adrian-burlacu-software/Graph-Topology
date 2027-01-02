import unittest
import numpy as np
import torch
from context_train import Learned
from context_eval import KINDS,episode,suite


class TestContext(unittest.TestCase):
    def test_worlds(self):
        for k in KINDS:
            y,p,s = episode(k,35001,128)
            self.assertTrue(np.all(p!=np.arange(64)))
            self.assertTrue(np.all(np.take_along_axis(p,p,1)==np.arange(64)))
            self.assertTrue(np.all(np.take_along_axis(y,p,1)^y==s[:,None]))

    def test_distance(self):
        model = Learned()
        x,y,q,*_ = suite(92000,16)['local']
        x,y,q = x.cpu(),y.cpu(),q.cpu()
        z = model(x,y,q)
        torch.testing.assert_close(z,model(x.flip(2),y,q.flip(1)))
        z.sum().backward()
        self.assertTrue(torch.all(model.distance.grad.abs()>0))


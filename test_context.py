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


    def test_matched_controls(self):
        from context_selector import quartet
        from context_heads import Heads
        from context_axis import Axis
        x,y,q,t = (a.cpu() for a in quartet(31500,24,True))
        self.assertTrue(torch.equal(t[:,0],-t[:,1]))
        self.assertTrue(torch.equal(t[:,:2],t[:,2:]))
        self.assertFalse((x[:,:,None,:]==q[:,None,:,:]).all(-1).any())
        for factory,arms in [(Heads,('dual','tied')),(Axis,('axis','pooled'))]:
            a,b = map(factory,arms)
            b.load_state_dict(a.state_dict())
            z = a(x,y,q[:,0])
            torch.testing.assert_close(z,a(x.flip(2),y,q[:,0].flip(1)))
            if factory==Heads:
                torch.testing.assert_close(z,b(x,y,q[:,0]))
            z.sum().backward()
            self.assertTrue(torch.isfinite(a.distance.grad).all())


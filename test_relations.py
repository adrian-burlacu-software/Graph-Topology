import unittest
import numpy as np
import torch
from relation_data import X,worlds,MASKS
from relation_confirm import generate,FAMILIES
from relation_train import build
from relation_kernel import Kernel


class RelationTests(unittest.TestCase):
    def test_world_split(self):
        for sizes in ([1,2,3],[4,5,6]):
            y,m,sign = worlds(883,128,sizes)
            pairs = np.arange(64)^m[:,None]
            self.assertTrue(np.all((y^np.take_along_axis(y,pairs,1))==sign[:,None]))
            self.assertTrue(np.isin(X[m].sum(1),sizes).all())
            self.assertTrue(np.all(sum(((y[:,np.arange(64)^t]^y)==(y[:,t]^y[:,0])[:,None]).all(1)
                                       for t in MASKS)==1))

    def test_novel(self):
        for k in FAMILIES:
            y,p,s = generate(k,256,316)
            self.assertTrue(np.all((y^np.take_along_axis(y,p,1))==s[:,None]))
            self.assertTrue(np.all(np.take_along_axis(p,p,1)==np.arange(64)))
            for t in MASKS:
                self.assertFalse(((y[:,np.arange(64)^t]^y)==(y[:,t]^y[:,0])[:,None]).all(1).any())

    def test_label_intervention(self):
        from relation_eval import data
        x,y,q,t,loc,noise,_,_ = data(2222,4,256)
        self.assertFalse((x==q[:,None]).all(-1).any())
        self.assertLessEqual(int(loc.sum(1).max()),1)
        self.assertTrue(torch.equal(y[~loc],torch.where(loc,-y,y)[~loc]))

    def test_gradient_and_input_shapes(self):
        x = torch.randn(4,32,6).sign()
        y = torch.randn(4,32).sign()
        q = torch.randn(4,6).sign()
        for m in [build('transformer'),build('raw'),build('relative'),
                  Kernel('narrow'),Kernel('wide'),Kernel('channel')]:
            z = m(x,y,q)
            self.assertEqual(z.shape,(4,))
            z.sum().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in m.parameters()))


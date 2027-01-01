import unittest
from unittest.mock import patch
import torch
import numpy as np
from models import build
from stability import delayed,weight
from futures import runner
from linked import training_batch


class StabilityTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual([weight(i) for i in [0,1999,2000,2249,2499,3999]],
                         [0.,0.,.002,.5,1.,1.])

    def test_matched(self):
        model = build('two')
        b,fn = delayed()
        old,original = runner('nine')
        with patch('futures.observe',side_effect=AssertionError('unexpected label')):
            for i in [999,1999,2249,2499,3999]:
                x,y = b(np.random.default_rng(i),32,i)
                for other in (training_batch,old):
                    xx,yy = other(np.random.default_rng(i),32,i)
                    self.assertTrue(torch.equal(x,xx) and torch.equal(y,yy))
                z,_,loss = fn(model,x,y,'ramp')
                base = torch.nn.functional.cross_entropy(model(x),y)
                full = original(model,x,y,'nine')[2]
                torch.testing.assert_close(loss,base+weight(i)*(full-base))
                torch.testing.assert_close(z,model(x))
                model.zero_grad()
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

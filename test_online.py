import unittest
from unittest.mock import patch
from itertools import product
import numpy as np
import torch
from online import make_runner
from models import build
from linked import training_batch
from choose import cost


class OnlineTests(unittest.TestCase):
    def test_schedule_and_supervision(self):
        for mode in ('learn3','rand3'):
            model = build('two')
            batch,loss,log = make_runner()
            with patch('futures.observe',side_effect=AssertionError('extra label')):
                for i,refreshes in [(999,0),(1000,1),(1099,1),(1100,2)]:
                    x,y = batch(np.random.default_rng(i),32,i)
                    a,b = training_batch(np.random.default_rng(i),32,i)
                    self.assertTrue(torch.equal(x,a) and torch.equal(y,b))
                    z,_,v = loss(model,x,y,mode)
                    torch.testing.assert_close(z,model(x))
                    self.assertEqual(len(log),refreshes)
                    if log:
                        self.assertEqual([k//4 for k in log[-1]['ids']],[0,1,2])
                    model.zero_grad()
                    v.backward()
                    self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_learned_choice(self):
        batch,loss,log = make_runner()
        x,y = batch(np.random.default_rng(42),32,1000)
        answers = torch.randint(0,4,(64,12),generator=torch.Generator().manual_seed(7))
        with patch('online.predict',side_effect=[answers,answers[:,:3]]) as mock:
            loss(build('two'),x,y,'learn3')
            self.assertEqual([len(c.args[2]) for c in mock.call_args_list],[12,3])
        def collisions(ids):
            return cost(answers.numpy()[:,ids] @ np.array([16,4,1]))
        self.assertEqual(collisions(log[0]['ids']),min(map(collisions,product(range(4),range(4,8),range(8,12)))))


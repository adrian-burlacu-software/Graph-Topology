import unittest
from unittest.mock import patch
import torch
from timing import Engine,head
from timing_eval import run,schedule,MODES,REFRESH,SCORE
from models import build
from reuse_stress import streams
from refresh import rollout


class TimingTests(unittest.TestCase):
    def setUp(self):
        with patch('timing.torch.load',return_value=build('two').state_dict()):
            self.e = Engine(601,'cpu')
        self.x,_ = streams(32,16,321)
        self.head = head()

    def test_reference(self):
        for m,d in [('none',16),('always',1)]:
            p = run(self.e,self.head,self.x,m,None)
            self.assertTrue(torch.equal(p,rollout(self.e.model,self.x,d)))

    def test_budgets(self):
        for m in MODES[2:]+['block4','block8','scramble4','scramble8']:
            d = int(m[-1])
            trace = []
            run(self.e,self.head,self.x,m,schedule(32,16,m,'cpu'),trace)
            counts = torch.bincount(torch.cat(trace),minlength=32)
            target = 32*15*(1/d+(SCORE/REFRESH if m.startswith('cost') else 0))
            self.assertEqual(int(counts.sum()),round(target))
            if m.startswith(('block','scramble','period','cost')):
                self.assertLessEqual(int(counts.max()-counts.min()),1)
            for ids in trace:
                self.assertEqual(len(ids.unique()),len(ids))

    def test_no_lookahead(self):
        for m in ('adaptive4','block4'):
            a,b = [],[]
            run(self.e,self.head,self.x,m,None,a)
            x = self.x.clone()
            x[:,8:] = x[:,8:].flip(0)
            run(self.e,self.head,x,m,None,b)
            for i in range(5):
                self.assertTrue(torch.equal(a[i],b[i]))


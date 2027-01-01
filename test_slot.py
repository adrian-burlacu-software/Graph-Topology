import json
import math
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from slot_train import ROOT, Slots, KINDS
from slot_bound import bounds
from local_rule import extract, roll
from vote_refresh import audit, ballots, plurality, initial, iterate
from compile_refresh import compile_model, run
from timing import Engine, streams
from models import build
from skip_eval import execute


class SlotTests(unittest.TestCase):
    def test_bounds_at_all_corners(self):
        a,b,k = torch.cartesian_prod(torch.arange(4),torch.arange(4),torch.arange(3)).T
        pair = F.one_hot(torch.stack([a,b],1),4).double()
        corners = torch.cartesian_prod(*[torch.arange(2)]*8).bool().reshape(256,1,2,4)
        eps = .025
        probes = torch.where(corners,(pair+eps).clamp_max(1),(pair-eps).clamp_min(0))
        for kind in KINDS:
            torch.manual_seed(125)
            model = Slots(kind).double()
            lo,hi = bounds(model,pair,k,eps)
            p = model.update(probes.flatten(0,1),k.repeat(256)).view(256,48,2,4)
            # Direct softmax log odds cancel the normalization term.
            diff = p.log()-p[:,:,:,:1].log()
            self.assertTrue((diff >= lo-hi[:,:,:1]-1e-10).all())
            self.assertTrue((diff <= hi-lo[:,:,:1]+1e-10).all())

    def test_calibrated_margin(self):
        for kind in KINDS:
            for seed in range(801,811):
                folder = ROOT/f'{kind}-{seed}'
                r = json.loads((folder/'scale.json').read_text())
                self.assertLessEqual(3*math.exp(-r['factor']*r['margin']),
                                     r['eps']/(1-r['eps']))
                self.assertLessEqual(r['deviation'],r['eps'])
                self.assertEqual(r['errors'],0)
                self.assertEqual(r['counts']['1024']['calibrated'],128)
                self.assertEqual(json.loads((folder/'time.json').read_text())['calibrated']['changed'],0)

    def test_local_rule(self):
        target = audit('cpu')
        pooled,single = extract(target)
        self.assertTrue(torch.equal(pooled,single))
        self.assertEqual(roll(pooled.numpy(),7,64,128,321),{'128':64})
        self.assertEqual(plurality(torch.tensor([[2,1],[1,2]])).tolist(),[2,1])

    def test_compiled_odd_even(self):
        with patch('timing.torch.load',return_value=build('two').state_dict()):
            e = Engine(601,'cpu')
        tables = compile_model(e,[],'cpu')
        self.assertTrue(torch.equal(ballots(e,'cpu')[0,0],tables[2]))
        for depth in (1,2,3,8,9):
            x,y = streams(24,depth,234)
            ref = execute(e,x,'always')
            for mode in ('discrete','full','hybrid'):
                self.assertTrue(torch.equal(ref,run(e,x,tables,mode)))
            op = tables[1][tuple(x[:,3:-1].permute(2,0,1))].T
            state = iterate(initial(x),op,audit('cpu'))
            self.assertTrue(torch.equal(tables[0][state],y))


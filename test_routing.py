import unittest
import torch
from routing import cases, commands, encode, Controller
from routing_prefix import consensus
from routing_induce import infer
from routing_stress import data, robust, decode
from routing_marginal import Marginal


class RoutingTests(unittest.TestCase):
    def test_examples(self):
        familiar,held = [encode(commands(h)) for h in (False,True)]
        self.assertEqual(len(torch.cat([familiar,held]).unique(dim=0)),18)
        self.assertTrue((familiar.sum(0)>0).all() and (held.sum(0)>0).all())
        x,y,_ = cases('FF')
        test,target,_ = cases('HH')
        self.assertEqual(len(x),1152)
        self.assertEqual(len(test),288)
        weights,func = infer(x,y)
        self.assertTrue(torch.equal(consensus(x,y),decode(x[:,:2],weights,func)))
        self.assertTrue(torch.equal(decode(test,weights,func),target))
        self.assertTrue(torch.equal(infer(x.flip(0),y.flip(0))[0],weights))

    def test_unsupervised_permutation(self):
        (x,y),(test,target) = data(10001,[2,0,1])
        for method in (infer,robust):
            self.assertTrue(torch.equal(decode(test,*method(x,y)),target))
            with self.assertRaises(ValueError):
                method(x[:12],y[:12])

    def test_no_route_leakage(self):
        x,_,ops = cases('HH')
        for cls in (Controller,Marginal):
            for kind in ('expert','shared'):
                model = cls(kind)
                self.assertTrue(torch.equal(model(x),model(x,ops.flip(0))))
                model(x).sum().backward()
                self.assertGreater(model.route.weight.grad.norm(),0.)

    def test_equal_for_discrete_input_and_gate(self):
        x,_,ops = cases('H')
        for kind in ('expert','shared'):
            a,b = Controller(kind),Marginal(kind)
            b.load_state_dict(a.state_dict())
            self.assertTrue(torch.allclose(a(x,alter='hard'),b(x,alter='hard'),atol=1e-6))


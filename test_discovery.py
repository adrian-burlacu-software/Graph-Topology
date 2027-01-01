import unittest
import numpy as np
import torch
from discover import identify,dependencies,BITS,CODE
from discover_eval import world
from discover_partial import complete
from discover_sparse import recover
from discover_stress import generated
from discover_rules import infer_rules,predict
from discover_graph import learn_graph,assign
from discover_symmetry import predict as transfer
from discover_scale import data
from audit_symmetry import scrambled
from discover_neural import Neural


class DiscoveryTests(unittest.TestCase):
    def test_exact_grids_and_shuffle(self):
        for kind in ('original','mixed','random'):
            (x,y,seen),(_,_,held) = world(77,(2,1,0),kind)
            self.assertFalse(set(seen)&set(held))
            cues,fits,_,_ = identify(x,y)
            self.assertEqual(len(fits),1)
            ref = np.stack([seen[tuple(c)] for c in cues])
            np.testing.assert_array_equal(fits[0],ref)
            a,b = recover(x[::-1],y[::-1])
            np.testing.assert_array_equal(a,cues)
            np.testing.assert_array_equal(b,ref)
            with self.assertRaises(ValueError):
                complete(x[:-1],y[:-1])

    def test_seven_classes(self):
        (x,y,seen),held = generated(15005)
        cues,answers,n = complete(x,y)
        self.assertEqual(n,7)
        self.assertEqual(len(answers),1)
        rules = infer_rules(cues,answers[0])
        for c,m in held.items():
            np.testing.assert_array_equal(predict(rules,np.array(c)),m)

    def test_dependencies(self):
        changed,influence = dependencies(np.arange(8))
        self.assertFalse(changed.any())
        np.testing.assert_array_equal(influence,np.eye(3,dtype=bool))
        x = BITS.copy()
        x[:,2] = x[:,0]^x[:,1]
        changed,influence = dependencies(x@CODE)
        np.testing.assert_array_equal(changed,[False,False,True])
        np.testing.assert_array_equal(influence[2],[True,True,False])

    def test_marked_scrambled(self):
        x,y,h = scrambled(17001,'mixed')
        c,f,_ = complete(x,y)
        rules = learn_graph(c,f[0],True)
        for key,truth in h.items():
            np.testing.assert_array_equal(transfer(rules,key),truth)

    def test_scale_and_rejection(self):
        for shared,expected in [(4,8),(3,6),(0,0)]:
            cues,t,m,h = data(20001,16,shared)
            fitted = assign(t)
            np.testing.assert_array_equal(fitted,m)
            rules = learn_graph(cues,fitted)
            accepted = {k:transfer(rules,k) for k in h}
            self.assertEqual(sum(v is not None for v in accepted.values()),expected)
            for k,v in accepted.items():
                if v is not None:
                    np.testing.assert_array_equal(v,h[k])

    def test_associative_loss_indices(self):
        (x,y,_),_ = world(98,(1,0,2),'mixed')
        cues,maps,_,_ = identify(x,y)
        truth = torch.tensor(maps[0],dtype=torch.long)
        target = truth[:,truth].transpose(0,1)
        suffix = torch.nn.functional.one_hot(target,8).float().permute(2,0,1,3).reshape(8,-1)
        p = torch.nn.functional.one_hot(truth,8).float()
        left = (p.reshape(-1,8)@suffix).view(12,8,12,12,8)
        right = p[:,target].permute(1,3,2,0,4)
        self.assertTrue(torch.equal(left,right))
        for kind in ('lookup','expert','shared'):
            q = Neural(kind)(torch.tensor(cues,dtype=torch.float32))
            self.assertTrue(torch.allclose(q.sum(2),torch.ones_like(q[:,:,0])))
            self.assertFalse(torch.allclose(q.reshape(-1,8)@suffix,
                                             q[:,target].permute(1,3,2,0,4).reshape(96,-1)))


    def test_logical_elimination_and_ambiguity(self):
        from discover_constraints import constrain
        for kind in ('original','mixed','generated','random'):
            x,y,_ = scrambled(21001,kind)
            _,f,_ = complete(x,y)
            truth = f[0]
            table = truth[:,truth].transpose(1,0,2)
            allowed = constrain(table)
            self.assertTrue(np.all(allowed.sum(-1)==1))
            np.testing.assert_array_equal(allowed.argmax(-1),truth)
        # One repeated command observed to square to identity does not
        # distinguish identity from a swap. Neither may be eliminated.
        ambiguous = np.arange(2).reshape(1,1,2)
        self.assertTrue(constrain(ambiguous).all())

    def test_constraints_preserve_arbitrary_ground_truth(self):
        from discover_constraints import constrain
        rng = np.random.default_rng(411)
        for _ in range(50):
            maps = rng.integers(5,size=(4,5))
            table = maps[:,maps].transpose(1,0,2)
            allowed = constrain(table)
            self.assertTrue(np.take_along_axis(allowed,maps[...,None],axis=-1).all())


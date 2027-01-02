import unittest
import numpy as np
import torch
from meta_data import X,banks,families,unique,influence
from meta_train import draws,Meta,KINDS
from meta_eval import episodes,measure


class MetaTests(unittest.TestCase):
    def test_split(self):
        train,test = banks()
        sets = families()
        self.assertTrue((influence(train).sum(1)==4).all())
        all_tables = np.vstack((train,test,sets['parity4'][::2]))
        self.assertEqual(len(unique(all_tables,True)),len(all_tables))
        for name,d in [('majority',5),('parity5',5),('random5',5),('mux',6)]:
            self.assertTrue((influence(sets[name]).sum(1)==d).all())
        self.assertEqual(len(sets['majority']),192)
        self.assertEqual(len(sets['parity5']),12)

    def test_disjoint_queries(self):
        w,ids = draws(2301,10)
        self.assertTrue((np.sort(ids,axis=-1)==np.arange(64)).all())
        self.assertEqual(len(np.unique(X,axis=0)),64)

    def test_eval_is_frozen(self):
        x,y,_ = e = episodes(families()['parity5'],74)
        for k in KINDS:
            m = Meta(k).to(x.device).eval()
            before = {name:v.clone() for name,v in m.state_dict().items()}
            r = measure(m,e,48,'normal')
            self.assertEqual(r['queries'],16)
            self.assertEqual(len(r['correct']),len(x))
            self.assertTrue(all(torch.equal(v,before[n]) for n,v in m.state_dict().items()))
            self.assertTrue(all(p.grad is None for p in m.parameters()))


    def test_graph_no_query_access(self):
        from meta_axis import Axis
        from meta_cube import Cube
        x,y,_ = episodes(families()['mux'],98)
        for k,cls in [('axis',Axis),('tied',Axis),('cube',Cube)]:
            model = cls(k).to(x.device).eval()
            a,b,q = x[:9,:32],y[:9,:32],x[:9,32]
            with torch.no_grad():
                logits = model(a,b,q)
                torch.testing.assert_close(logits,model(a.flip(1),b.flip(1),q))
                idx = [2,3,4,0,1,5]
                torch.testing.assert_close(logits,model(a[:,:,idx],b,q[:,idx]),atol=2e-5,rtol=1e-4)
                self.assertEqual(model.all_inputs(a,b).shape,(9,64))

    def test_shell_counts(self):
        from meta_probe import shuffle
        x,y,_ = episodes(families()['parity4'],96)
        z = shuffle(x[:,:32],y[:,:32],x[:,32],11,True)
        d = (x[:,:32]!=x[:,32:33]).sum(2)
        for j in range(7):
            self.assertTrue(torch.equal(((d==j)*z).sum(1),((d==j)*y[:,:32]).sum(1)))

    def test_disjoint_orbits(self):
        from meta_orbits import orbit,proposed
        from meta_shift import fingerprints
        seen = set()
        for v in proposed().values():
            keys = fingerprints(orbit(v))
            self.assertFalse(seen & keys)
            seen.update(keys)


    def test_exhaustive_arity_and_hidden_twins(self):
        from meta_arity import all_functions
        from meta_replicate import designs
        for k,n in ((1,12),(2,150),(3,4360)):
            bits,worlds = all_functions(6,k)
            self.assertEqual(len(worlds),n)
            self.assertEqual(len(unique(worlds)),n)
            self.assertTrue((influence(worlds).sum(1)==k).all())
        _,y,_,order,valid,twin = designs()
        changed = np.take_along_axis(y!=twin,order,1)
        self.assertFalse(changed[:,:56].any())
        self.assertTrue(changed[:,56:].all())
        self.assertEqual(int(valid.sum()),3622)

    def test_width_equivalence(self):
        from meta_arity import Wider
        from meta_seven import Seven
        x,y,_ = episodes(families()['mux'],111)
        ref = Wider('axis').to(x.device).eval()
        seven = Seven('axis').to(x.device).eval()
        with torch.no_grad():
            for a,b in zip(ref.parameters(),seven.parameters()):
                b.copy_(a)
            a,b = x[:9,:32],y[:9,:32]
            torch.testing.assert_close(ref.predict_all(a,b),ref.all_inputs(a,b),atol=2e-5,rtol=1e-4)
            more = torch.cat([a,a[:,:,:1]],2)
            torch.testing.assert_close(ref.predict_all(more,b),seven.all_inputs(more,b),atol=2e-5,rtol=1e-4)


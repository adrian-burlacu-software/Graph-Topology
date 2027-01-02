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


    def test_curriculum(self):
        from context_compete import sample,conditional
        _,p,_ = conditional(12345,128,'local')
        w,ids = sample(p,'rival',51,64,3)
        w2,other = sample(p,'neighbor',51,64,3)
        self.assertTrue(np.array_equal(w,w2))
        self.assertTrue(np.array_equal(ids[:,:,32],other[:,:,32]))
        for stream in (ids,other):
            self.assertTrue((np.diff(np.sort(stream,axis=2),axis=2)>0).all())
            self.assertTrue((p[w,stream[:,:,32],None]==stream[:,:,:32]).any(2).all())
        for change in ((p^np.arange(64)).min(1),(p^np.arange(64)).max(1)):
            self.assertTrue(((ids[:,:,32]^change[w])[:,:,None]==ids[:,:,:32]).any(2).all())

    def test_nested_support(self):
        from context_selector import quartet
        small = quartet(50000,16,True,count=16)
        large = quartet(50000,16,True,count=60)
        match = (small[0][:,:,None]==large[0][:,None]).all(-1)
        self.assertTrue(match.any(2).all())
        torch.testing.assert_close(small[1],large[1].gather(1,match.long().argmax(2)))
        torch.testing.assert_close(small[2],large[2])


    def test_mask_isolation(self):
        from context_counts import Masked
        m = Masked('vary')
        x = torch.randint(0,2,(4,48,6)).float()*2-1
        y = torch.randint(0,2,(4,48)).float()*2-1
        q = torch.randint(0,2,(4,6)).float()*2-1
        z = m(x,y,q)
        visible = torch.arange(48)[None,:]<m.counts[:,None]
        torch.testing.assert_close(z,m(torch.where(visible[:,:,None],x,-x),torch.where(visible,y,-y),q))
        m.eval()
        for i,n in enumerate(m.counts.tolist()):
            m.pairs = torch.triu_indices(n,n,1)
            torch.testing.assert_close(z[i:i+1],m(x[i:i+1,:n],y[i:i+1,:n],q[i:i+1]))


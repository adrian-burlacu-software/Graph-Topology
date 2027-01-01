import unittest
from unittest.mock import patch
import numpy as np
import torch
from futures import runner,questions,observe,predict
from linked import training_batch,HIDDEN
from models import build
from test_linked import replay


class FutureTests(unittest.TestCase):
    def test_no_privileged_answers(self):
        with patch('futures.observe',side_effect=AssertionError('unexpected label')):
            batch,loss = runner('self')
            for i in [0,999,1000,2004,3999]:
                rng = np.random.default_rng(i)
                x,y = batch(rng,64,i)
                ref = training_batch(np.random.default_rng(i),64,i)
                self.assertTrue(torch.equal(x,ref[0]) and torch.equal(y,ref[1]))
                model = build('two')
                z,_,v = loss(model,x,y,'self')
                torch.testing.assert_close(z,model(x))
                v.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_replication(self):
        for mode in ('nine','select'):
            with patch('futures.observe',side_effect=AssertionError('unexpected label')):
                batch,obj = runner(mode)
                x,y = batch(np.random.default_rng(501),64,2014)
                ref = training_batch(np.random.default_rng(501),64,2014)
                self.assertTrue(torch.equal(x,ref[0]) and torch.equal(y,ref[1]))
                model = build('two')
                _,_,loss = obj(model,x,y,mode)
                loss.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_grouping(self):
        from futures import signatures,pair_variance
        from reuse import variance
        answers = torch.zeros(8,9,dtype=torch.long)
        answers[:,3] = torch.arange(8)%4
        answers[:,4] = torch.arange(8)//4
        self.assertEqual(len(signatures(answers,'select').unique()),8)
        answers[:,4] = 0
        answers[:,8] = torch.arange(8)//4
        self.assertEqual(len(signatures(answers,'nine').unique()),8)
        ids = torch.tensor([2,4,4,0,2,1,1,6])
        h = torch.randn(8,12,requires_grad=True)
        for loss in [variance, pair_variance]:
            h.grad = None
            val = loss(h,ids)
            val.backward()
            if loss==variance:
                ref = val.detach()
                grad = h.grad.clone()
            else:
                torch.testing.assert_close(val,ref)
                torch.testing.assert_close(h.grad,grad)

    def test_questions(self):
        model = build('two')
        for i in [1000,2003,2064,3999]:
            x,_ = training_batch(np.random.default_rng(42),64,i)
            probes = questions(i)
            for history in [x[:,:3],x[:,:-1]]:
                h = model.trajectory(history)[:,-1]
                guessed = predict(model,h,probes)
                observed = observe(history,probes)
                for j,q in enumerate(probes):
                    full = torch.cat([history,q.expand(len(x),-1,-1)],1)
                    self.assertTrue(torch.equal(guessed[:,j],model(full).argmax(1)))
                    self.assertEqual(observed[:,j].tolist(),[replay(row)[j] for row in full])
                    for row in full:
                        ops = row[3:-1,2].tolist()
                        self.assertFalse(set(zip(ops,ops[1:])).intersection(HIDDEN))




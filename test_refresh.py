import unittest
import torch
from refresh import truth,local,read,sets,rollout,streams
from models import build
from memory_eval import queries
from test_linked import replay


class RefreshTests(unittest.TestCase):
    def test_interpreter(self):
        x = local()
        self.assertEqual(len(torch.unique(x,dim=0)),6912)
        self.assertEqual(truth(x)[:,-1].tolist(),list(map(replay,x)))
        x,y = streams(48,128,1007128)
        self.assertTrue(torch.equal(y,truth(x)[:,-1]))

    def test_reads(self):
        model = build('two')
        x,_ = streams(24,4,91)
        q = model(queries(x)).argmax(1).reshape(-1,3)
        self.assertTrue(torch.equal(q,read(model,x[:,:-1])))
        self.assertTrue(torch.equal(q,rollout(model,x,4)))
        prefix = read(model,x[:,:5])
        expected = read(model,torch.cat([sets(prefix),x[:,5:-1]],1))
        self.assertTrue(torch.equal(expected,rollout(model,x,2)))


import unittest
import numpy as np
import torch
from linked import exhaustive, sample, training_batch, HIDDEN, FAMILIAR


def replay(sequence):
    state = {}
    for src,dst,op in sequence.tolist():
        if op < 4:
            state[dst] = op
        elif op == 4:
            if state[src] % 2:
                state[dst] ^= 1
        elif op == 5:
            if state[src] >= 2:
                state[dst] ^= 2
        elif op == 6:
            if state[src] % 2:
                state[dst] ^= 2
        else:
            assert op == 7
            return [state[i] for i in range(3)]


class LinkedTests(unittest.TestCase):
    def test_programs(self):
        for pairs in [HIDDEN,FAMILIAR]:
            x,y = exhaustive(pairs)
            self.assertEqual(len(x),2304*len(pairs))
            self.assertEqual(len(torch.unique(x,dim=0)),len(x))
            self.assertTrue((x[:,3,1]==x[:,4,0]).all())
            self.assertEqual(list(map(replay,x)),y.tolist())

    def test_matched(self):
        from linked_eval import matched, diagnostic
        x,y = exhaustive(HIDDEN)
        flip,control,active = matched(x)
        rows = torch.arange(len(x))
        self.assertTrue((y[flip]!=y).all())
        self.assertTrue(((y[control]!=y).sum(1)==1).all())
        self.assertTrue((y[rows,x[:,4,1]]==y[control,x[:,4,1]]).all())
        self.assertTrue((flip[flip]==rows).all())
        self.assertEqual(active.sum().item(),len(x)//2)
        self.assertTrue(all(v==1. for v in diagnostic(x,y,y).values()))

    def test_probes(self):
        from linked_probe import probes
        x,y = exhaustive(HIDDEN)
        for i,z in enumerate(probes(x,y)):
            actual = torch.tensor(list(map(replay,z)))
            rows = torch.arange(len(x))
            q = z[:,-1,1]
            self.assertTrue(torch.equal(actual[rows,q],y[rows,q]))
            if i==3:
                self.assertTrue(torch.equal(actual[rows,x[:,3,1]],y[rows,x[:,3,1]]))

    def test_training(self):
        rng = np.random.default_rng(42)
        for i in (0,501,1001,1503,2004,3999):
            x,y = training_batch(rng,512,i)
            for row,answer in zip(x,y):
                ops = row[3:-1,2].tolist()
                self.assertFalse(set(zip(ops,ops[1:])).intersection(HIDDEN))
                self.assertEqual(replay(row)[row[-1,1]],answer.item())
        x,y = sample(rng,512,32,True)
        self.assertEqual(list(map(replay,x)),y.tolist())

    def test_hand_example(self):
        # B=1 makes A go 2->3, triggering C=1->3.
        row = torch.tensor([[0,0,1],[0,1,2],[0,2,1],[0,1,4],[1,2,6],[0,2,7]])
        self.assertEqual(replay(row),[1,3,3])
        row[0,2] = 0
        self.assertEqual(replay(row),[0,2,1])




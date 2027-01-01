import unittest
from unittest.mock import patch
import torch
from models import build
from skip import examples, alphabet
from skip_eval import compile_gate, execute, controls
from skip_fast import paired
from timing import Engine, streams


class SkipTests(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(38)
            with patch('timing.torch.load', return_value=build('two').state_dict()):
                self.engine = Engine(601, 'cpu')
        self.x, _ = streams(48, 12, 72)

    def test_checked_parity(self):
        features, risk = examples(self.engine, 'cpu')
        self.assertEqual(features.shape, (1152, 30))
        gate = compile_gate((risk == 0).nonzero().flatten(), 'cpu')
        reference = execute(self.engine, self.x, 'always')
        self.assertTrue(torch.equal(reference, execute(self.engine, self.x, 'gate', gate)))
        self.assertTrue(torch.equal(reference, paired(self.engine, self.x, gate)[0]))

    def test_schedule(self):
        gate = compile_gate(list(range(0, 1152, 2)), 'cpu')
        self.assertEqual(gate[1][tuple(alphabet('cpu')[1].T)].tolist(), list(range(18)))
        trace = []
        execute(self.engine, self.x, 'gate', gate, trace=trace)
        mask = torch.stack(trace)
        self.assertTrue(mask.any())
        self.assertFalse(mask[0].any() or (mask[1:] & mask[:-1]).any())
        for plan in controls(mask).values():
            self.assertEqual(sum(map(len, plan)), int((~mask).sum()))
        changed = self.x.clone()
        changed[:, 8:] = changed[:, 8:].roll(1, 0)
        prefix = []
        execute(self.engine, changed, 'gate', gate, trace=prefix)
        self.assertTrue(torch.equal(mask[:5], torch.stack(prefix[:5])))

    def test_extremes(self):
        for ids, policy, count in [([], 'always', 11), (list(range(1152)), 'alternate', 6)]:
            pred, calls = paired(self.engine, self.x, compile_gate(ids, 'cpu'))
            self.assertEqual(calls, count*len(self.x))
            self.assertTrue(torch.equal(pred, execute(self.engine, self.x, policy)))


    def test_replay_and_cache(self):
        import numpy as np
        from skip import rebuild
        from skip_cache import cached
        from skip_repeat import path, replay
        cache = rebuild(self.engine, alphabet('cpu')[0])
        baseline = execute(self.engine, self.x, 'always')
        risk = examples(self.engine,'cpu')[1].numpy()
        masks = np.stack([risk==0, (risk==0) & (np.arange(1152)%2==0)])
        counts = replay(path(self.engine,self.x),masks)
        for mask, expected in zip(masks,counts):
            gate = compile_gate(np.flatnonzero(mask).tolist(),'cpu')
            trace = []
            pred = execute(self.engine,self.x,'gate',gate,trace=trace)
            self.assertTrue(torch.equal(pred,baseline))
            self.assertEqual(int(torch.stack(trace).sum()),expected)
            for mode in ('adaptive','always'):
                self.assertTrue(torch.equal(cached(self.engine,self.x,cache,gate,mode)[0],baseline))

    def test_budget_evidence(self):
        import json
        from skip import ROOT, SEEDS
        for seed in SEEDS:
            folder = ROOT/str(seed)
            raw = json.loads((folder/'gate.json').read_text())
            self.assertEqual(raw['skip_ids'],[i for i,n in enumerate(raw['failures_by_id']) if n==0])
            arms = json.loads((folder/'budget.json').read_text())['arms']
            for row in arms.values():
                self.assertEqual(len(set(row['tested'])),288)
                self.assertEqual(row['accepted'],len(set(row['tested']).intersection(raw['skip_ids'])))
                self.assertEqual(row['changed'],0)


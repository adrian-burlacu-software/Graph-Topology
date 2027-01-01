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


import unittest
import numpy as np
import torch
from choose import candidates,fit,execute,random_policy
from models import build
from futures import predict


class SelectionTests(unittest.TestCase):
    def test_exact_budget(self):
        model = build('two')
        pool = candidates()
        h = torch.randn(256,12)
        outputs = predict(model,h,pool)
        rules = model.rules(model.features(pool))
        policies = fit(outputs.numpy())
        for policy in [random_policy(143),*policies.values()]:
            self.assertEqual(list(map(len,policy)),[1,4,16])
            for i in range(16):
                self.assertEqual({policy[0][0]//4,policy[1][i//4]//4,
                                  policy[2][i]//4},{0,1,2})
            node = torch.zeros(len(h),dtype=torch.long)
            for level in policy:
                node = 4*node+outputs[torch.arange(len(h)),torch.tensor(level)[node]]
            self.assertTrue(torch.equal(node,execute(model,h,rules,policy)))

    def test_selector_uses_answers(self):
        answers = np.zeros((64,12),dtype=int)
        for i,k in enumerate([3,5,10]):
            answers[:,k] = (np.arange(64)//4**i)%4
        policy = fit(answers)
        self.assertEqual([level[0] for level in policy['static']],[3,5,10])


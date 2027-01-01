"""Use attention only to infer control, with the same downstream cells."""
from pathlib import Path
import sys
import torch
from torch import nn
from routing import Controller, train
from routing_eval import evaluate, report

ROOT = Path('attention_runs')
ARMS = ('attn_expert','attn_shared')
SEEDS = range(911,916)


class CueAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(9,8)
        self.layer = nn.TransformerEncoderLayer(8,2,16,dropout=0.,activation='gelu',batch_first=True)
        self.head = nn.Linear(8,9)

    def forward(self,cues):
        # A bag of exactly three active opaque IDs. No ordering or position labels.
        ids = cues.flatten(0,-2).topk(3).indices
        h = self.layer(self.embedding(ids))
        return self.head(h.mean(1)).reshape_as(cues)


def builder(kind):
    model = Controller(kind[5:])
    model.route = CueAttention()
    return model


if __name__=='__main__':
    torch.set_num_threads(1)
    if '--train' in sys.argv:
        for seed in SEEDS:
            for kind in ARMS:
                train(kind,seed,ROOT,builder)
                evaluate(kind,seed,ROOT,builder)
                print(seed,kind,flush=True)
    report(ARMS,SEEDS,ROOT)


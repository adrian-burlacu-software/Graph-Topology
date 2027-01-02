"""Keep the six-input mixture but remove neighborhood-based generation."""
import sys
import zlib
import torch
from pathlib import Path
from meta_shift import augmented,ARMS,NEW,tests,agreement
from meta_train import SEEDS,train
from meta_eval import evaluate,report

ROOT = Path('meta_neutral')


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--train' in sys.argv:
        bank = augmented(True)
        print(zlib.crc32(bank.tobytes()),agreement(bank),flush=True)
        for s in SEEDS:
            for k in ARMS:
                train(k,s,bank,ROOT)
    if '--score' in sys.argv:
        e = tests()
        for s in SEEDS:
            for k in ARMS:
                evaluate(k,s,e,ROOT)
    report(ROOT,ARMS,SEEDS,NEW)


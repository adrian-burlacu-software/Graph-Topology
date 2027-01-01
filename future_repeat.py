"""Prespecified paired replication. Both arms see only ordinary one-answer labels."""
from pathlib import Path
import argparse
from future_eval import score,report
from futures import runner
from linked import training_batch
from memory_run import train
from reuse_eval import paths


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train',action='store_true')
    args = parser.parse_args()
    modes = ['plain','nine']
    seeds = [501,502,503]
    if args.train:
        cases = dict(heldout=paths(seed=932600),arbitrary=paths(seed=932601,random_edges=True))
        for seed in seeds:
            for mode in modes:
                root = Path('futures')/mode
                batch,objective = runner(mode) if mode=='nine' else (training_batch,None)
                train('two',seed,root,4000,.006,batch,objective,mode)
                score(mode,seed,cases,stress_seed=932700)
    report(modes,seeds)


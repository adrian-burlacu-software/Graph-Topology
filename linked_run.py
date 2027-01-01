import argparse
from linked import training_batch
from memory_run import train

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',default='links')
    parser.add_argument('--models',nargs='+',default=['signed','gru','transformer'])
    parser.add_argument('--seeds',type=int,nargs='+',default=[301,302,303])
    parser.add_argument('--lr',type=float,default=.006)
    parser.add_argument('--steps',type=int,default=4000)
    args = parser.parse_args()
    for seed in args.seeds:
        for name in args.models:
            train(name,seed,args.root,args.steps,args.lr,training_batch)


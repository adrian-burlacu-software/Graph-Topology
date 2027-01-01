from online_audit import separation
from future_audit import audit
from choose import candidates
from pathlib import Path
import torch
import json

if __name__ == '__main__':
    torch.set_num_threads(1)
    sizes = separation()
    for seed in (701,702,703):
        folder = Path(f'futures/learn3/two-{seed}')
        policy = json.loads((folder/'policy.json').read_text())
        stats = audit('learn3',seed,120000,candidates()[policy[-1]['ids']])
        stats['sufficient'] = sum(sizes[tuple(t['ids'])]==64 for t in policy)
        (folder/'audit.json').write_text(json.dumps(stats,indent=2))
        print(seed,stats)


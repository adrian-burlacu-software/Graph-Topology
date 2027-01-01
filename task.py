"""Only the generator sees the semantics of the eight opcodes."""
import numpy as np
import torch

# Flip bit 0, flip bit 1, then the two controlled flips.
TABLE = np.array([[1,0,3,2], [2,3,0,1], [0,1,3,2], [0,3,2,1]])


def batch(rng, n, depth, noise=4, novel=False):
    """Each target stream contains a stale write, a correction and d operations."""
    rows = np.arange(n)
    query = rng.integers(3, size=n)
    initial = rng.integers(4, size=n)
    old = (initial + rng.integers(1, 4, n)) % 4
    ops = [rng.integers(4, size=n)]
    where = rng.integers(max(1, depth-1), size=n)
    answer = initial.copy()
    for i in range(depth):
        if i:
            delta = rng.choice([0,2,3], n)
            if novel:
                delta[where == i-1] = 1
            ops.append((ops[-1] + delta) % 4)
        answer = TABLE[ops[i], answer]
    length = depth + 2 + noise
    pos = np.sort(rng.random((n, length)).argsort()[:, :depth+2], axis=1)
    keys = (query[:, None] + rng.integers(1, 3, (n,length))) % 3
    codes = rng.integers(8, size=keys.shape)
    keys[rows[:,None], pos] = query[:,None]
    codes[rows[:,None], pos] = np.stack([old+4, initial+4, *ops], axis=1)
    x = np.stack([np.broadcast_to(query[:,None], keys.shape), keys, codes], -1)
    return torch.from_numpy(x).long(), torch.from_numpy(answer).long(), pos


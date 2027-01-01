"""Identify transition maps by constraint propagation and pair graph matching."""
from collections import defaultdict
import numpy as np


def assign(table):
    # table[first command, initial state, second command] = final state ID.
    m,n,_ = table.shape
    sig,idx = np.unique(table.reshape(-1,m),axis=0,return_inverse=True)
    if len(sig)!=n:
        raise ValueError('Not all states are distinguishable and reachable')
    cls = idx.reshape(m,n)
    # g assigned to state s implies cls[c,s] assigned to sig[g,c] for all c.
    solutions = []
    for anchor in range(n):
        labels = np.full(n,-1)
        reverse = np.full(n,-1)
        stack = [(0,anchor)]
        while stack:
            g,s = stack.pop()
            if labels[g]==s:
                continue
            if labels[g]!=-1 or reverse[s]!=-1:
                break
            labels[g],reverse[s] = s,g
            stack.extend(zip(cls[:,s],sig[g]))
        else:
            if (labels<0).any():
                raise ValueError('Disconnected anchor')
            solutions.append(labels[cls])
    if len(solutions)!=1:
        raise ValueError('Ambiguous assignment')
    return solutions[0]


def pair_index(maps):
    # Relabeling preserves the joint indegree distribution of two commands.
    m,n = maps.shape
    degrees = np.stack([np.bincount(f,minlength=n) for f in maps])
    base = int(degrees.max())+1
    buckets = defaultdict(list)
    for i in range(m):
        for j in range(m):
            if i!=j:
                bucket = np.sort(base*degrees[i]+degrees[j]).tobytes()
                buckets[bucket].append((i,j))
    return buckets


def canonical(pair,anchor=None):
    # Refine each vertex by current color, colored successors and predecessors.
    n = pair.shape[1]
    incoming = [[[] for _ in range(n)] for _ in pair]
    for k,f in enumerate(pair):
        for s,t in enumerate(f):
            incoming[k][t].append(s)
    colors = [int(i==anchor) for i in range(n)]
    while True:
        keys = [(colors[s],colors[pair[0,s]],colors[pair[1,s]],
                 tuple(sorted(colors[t] for t in incoming[0][s])),
                 tuple(sorted(colors[t] for t in incoming[1][s]))) for s in range(n)]
        ids = {v:i for i,v in enumerate(sorted(set(keys)))}
        new = [ids[k] for k in keys]
        if len(ids)==n:
            labels = np.array(new)
            canonical_pair = labels[pair[:,labels.argsort()]]
            return canonical_pair.tobytes(),labels
        if new==colors:
            return None,None
        colors = new


def candidates(maps,mark=False):
    found = set()
    for pairs in pair_index(maps).values():
        if len(pairs)<2:
            continue
        catalog = defaultdict(list)
        for i,j in pairs:
            pair = maps[[i,j]]
            key,order = canonical(pair)
            if key is None and mark:
                for anchor in range(pair.shape[1]):
                    rooted_key,local = canonical(pair,anchor)
                    if local is not None:
                        catalog[rooted_key].append(local)
            if key is not None:
                catalog[key].append(order)
        for orders in catalog.values():
            for a in orders:
                for b in orders:
                    if a is not b:
                        found.add(tuple(b.argsort()[a]))
    return found


def learn_graph(cues,maps,mark=False):
    known = {tuple(f):j for j,f in enumerate(maps)}
    if len(known)!=len(maps):
        return []
    rules = []
    for p in candidates(maps,mark):
        perm = np.array(p)
        transformed = perm[maps[:,perm.argsort()]]
        targets = np.array([known.get(tuple(f),-1) for f in transformed])
        ok = targets>=0
        if 2*ok.sum()<len(maps) or ok.all():
            continue
        left,right = cues[ok],cues[targets[ok]]
        active = left.any(0)
        eq = (left.T[:,None,:]==right.T[None,:,:]).all(-1)&active[:,None]
        if not np.array_equal(eq.sum(0),right.any(0)) or not np.array_equal(eq.sum(1),active):
            continue
        eligible = ~cues[:,~active].any(1)
        moved = cues@eq.astype(int)
        included = (moved[:,None,:]==cues[None,:,:]).all(2).any(1)
        if np.array_equal(included[eligible],ok[eligible]):
            rules.append((int(ok.sum()),{tuple(c):f for c,f in zip(moved[eligible],transformed[eligible])}))
    return rules



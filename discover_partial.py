"""Handle one fewer observable class than the size of the state space."""
import numpy as np
from discover import CODE,LABELS


def complete(x,y):
    cues,idx = np.unique(x[:,1:,3:].reshape(-1,x.shape[-1]-3),axis=0,return_inverse=True)
    first,second = idx.reshape(-1,2).T
    start = x[:,0,:3].astype(int)@CODE
    end = y.astype(int)@CODE
    grid = np.full((len(cues),8,len(cues)),-1,dtype=int)
    grid[first,start,second] = end
    if np.any(grid<0) or not np.array_equal(grid[first,start,second],end):
        raise ValueError('Need a complete consistent grid')
    sig,g = np.unique(grid.reshape(-1,len(cues)),axis=0,return_inverse=True)
    g = g.reshape(len(cues),8)
    size = len(sig)
    if size not in (7,8):
        raise ValueError(f'Unsupported class count {size}')
    # Assign a representative physical state per observable class.
    # An eighth state can be unused or have the same continuation as a representative.
    answers = {}
    for extra in ([-1] if size==8 else range(-1,size)):
        classes = np.arange(8)
        if size==7:
            classes[-1] = extra
        labels = LABELS
        reverse = classes[labels.argsort(1)]
        for j,c in np.ndindex(8,len(cues)):
            if classes[j]<0:
                continue
            # The class of f_c(labels[j]) is determined by the prefix grid.
            keep = reverse[:,sig[classes[j],c]]==g[c,labels[:,j]]
            reverse,labels = reverse[keep],labels[keep]
            if not len(labels):
                break
        for labeling in labels:
            if extra<0:
                maps = labeling[g]
            else:
                maps = sig[classes[labeling.argsort()]].T
            if np.array_equal(maps[second,maps[first,start]],end):
                answers[maps.tobytes()] = maps
    return cues,list(answers.values()),size



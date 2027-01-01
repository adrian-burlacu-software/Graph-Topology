import torch
from torch import nn


class Inputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("eye", torch.eye(14))

    def features(self, x):
        q, k, op = x.unbind(-1)
        return self.eye[q] + self.eye[k+3] + self.eye[op+6]


class Transformer(Inputs):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(14, 24)
        self.layers = nn.Sequential(*[
            nn.TransformerEncoderLayer(24, 4, 48, dropout=0., batch_first=True)
            for _ in range(2)])
        t = torch.arange(64)[:,None] / (10000 ** (torch.arange(12)/12))
        self.register_buffer("pos", torch.cat([t.sin(), t.cos()], 1))
        self.out = nn.Linear(24, 4)

    def forward(self, x):
        h = self.project(self.features(x)) + self.pos[:x.size(1)]
        return self.out(self.layers(h)[:, -1])


class Transition(Inputs):
    """Learn a conditional distribution over next states for each source state."""
    def __init__(self, overwrite=False, gated=False):
        super().__init__()
        self.overwrite = overwrite
        self.gated = gated
        width, outputs = (84, 13) if overwrite else (56, 145 if gated else 144)
        self.rules = nn.Sequential(nn.Linear(14, width), nn.GELU(),
                                   nn.Linear(width, width if overwrite else outputs))
        if overwrite:
            self.rules.extend([nn.GELU(), nn.Linear(width, outputs)])
        self.start = nn.Parameter(torch.zeros(12))
        self.out = nn.Linear(12, 4)

    def forward(self, x):
        z = self.rules(self.features(x))
        h = self.start.softmax(-1).expand(x.size(0), -1)
        if self.overwrite:
            gate = z[..., :1].sigmoid()
            value = z[..., 1:].softmax(-1)
            for g, v in zip(gate.unbind(1), value.unbind(1)):
                h = h + g * (v-h)
        else:
            matrices = z[..., :144].unflatten(-1, (12,12)).softmax(-1)
            if self.gated:
                g = z[...,144,None,None].sigmoid()
                matrices = (1-g)*torch.eye(12,device=x.device) + g*matrices
            for m in matrices.unbind(1):
                h = (h[:,None] @ m).squeeze(1)
        return self.out(h)


class GRU(Inputs):
    def __init__(self):
        super().__init__()
        self.cell = nn.GRU(14, 48, batch_first=True)
        self.out = nn.Linear(48, 4)

    def forward(self, x):
        return self.out(self.cell(self.features(x))[1][0])


class Adaptive(Inputs):
    """Event-conditioned transition with nonlinear state recovery."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.rules = nn.Sequential(nn.Linear(14,56), nn.GELU(), nn.Linear(56,144 if mode == 'sharpen' else 156))
        self.start = nn.Parameter(torch.zeros(12))
        self.out = nn.Linear(12,4)

    def trajectory(self,x):
        z = self.rules(self.features(x))
        m = z[...,:144].unflatten(-1,(12,12))
        bias = z[...,144:]
        h = self.start.expand(x.size(0),-1)
        if self.mode == 'sharpen':
            m = m.softmax(-1)
            h = h.softmax(-1)
        history = []
        for matrix,b in zip(m.unbind(1), bias.unbind(1)):
            update = (h[:,None] @ matrix).squeeze(1)
            if self.mode == 'sharpen':
                h = (update.clamp_min(1e-8).log()*1.5).softmax(-1)
            elif self.mode == 'norm':
                h = nn.functional.layer_norm(h+update+b,(12,))
            else:
                h = (h+update+b).tanh()
            history.append(h)
        return torch.stack(history,1)

    def forward(self,x):
        return self.out(self.trajectory(x)[:,-1])


class TwoStage(Inputs):
    """Expand to 24 event-conditioned features before writing 12 coordinates."""
    def __init__(self):
        super().__init__()
        self.rules = nn.Sequential(nn.Linear(14,28), nn.GELU(), nn.Linear(28,312))
        self.mix = nn.Linear(24,12)
        self.start = nn.Parameter(torch.zeros(12))
        self.out = nn.Linear(12,4)

    def trajectory(self,x):
        z = self.rules(self.features(x))
        matrices = z[...,:288].unflatten(-1,(12,24))
        h = self.start.expand(x.size(0),-1)
        history = []
        for matrix,b in zip(matrices.unbind(1), z[...,288:].unbind(1)):
            features = ((h[:,None] @ matrix).squeeze(1)+b).tanh()
            h = (h + self.mix(features)).tanh()
            history.append(h)
        return torch.stack(history,1)

    def forward(self,x):
        return self.out(self.trajectory(x)[:,-1])


def build(name):
    if name == 'two':
        return TwoStage()
    if name in ('norm','signed','sharpen'):
        return Adaptive(name)
    if name == 'gru':
        return GRU()
    if name == 'gated':
        return Transition(gated=True)
    if name == 'transformer':
        return Transformer()
    return Transition(name == 'overwrite')





import math
import torch


class CrossLayer(torch.nn.Module):
    def __init__(self, gated):
        super().__init__()
        self.final = torch.nn.Sequential(torch.nn.Linear(1024,512),torch.nn.LayerNorm(512),torch.nn.GELU())
        self.middle = torch.nn.Sequential(torch.nn.Linear(2048,512),torch.nn.LayerNorm(512),torch.nn.GELU())
        self.dropout = torch.nn.Dropout(.2)
        self.output = torch.nn.Linear(512,50)
        torch.nn.init.zeros_(self.output.weight)
        torch.nn.init.zeros_(self.output.bias)
        self.gate = torch.nn.Linear(1024,512) if gated else None
        if self.gate is not None:
            torch.nn.init.zeros_(self.gate.weight)
            torch.nn.init.zeros_(self.gate.bias)

    def forward(self, x, z, base):
        a,b = self.final(x*32),self.middle(z*math.sqrt(2048))
        g = torch.sigmoid(self.gate(torch.cat((a,b),dim=1))) if self.gate is not None else .5
        return base + self.output(self.dropout(g*a+(1-g)*b)).double()

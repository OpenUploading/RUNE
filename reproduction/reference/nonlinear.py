"""E6 residual classifier and its training objective."""
import torch

def make_model(w, b, hidden, dropout, device):
    class ResidualClassifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('base_w', w.clone().double())
            self.register_buffer('base_b', b.clone().double())
            self.residual = torch.nn.Sequential(torch.nn.Linear(1024, hidden), torch.nn.GELU(), torch.nn.Dropout(dropout), torch.nn.Linear(hidden, 50))
            torch.nn.init.zeros_(self.residual[-1].weight)
            torch.nn.init.zeros_(self.residual[-1].bias)

        def forward(self, features):
            return features.double() @ self.base_w + self.base_b + self.residual(features.float() * 32).double()

    return ResidualClassifier().to(device)

def make_optimizer(model):
    return torch.optim.AdamW([
        {'params': [p for p in model.parameters() if p.ndim > 1], 'weight_decay': 0.001},
        {'params': [p for p in model.parameters() if p.ndim == 1], 'weight_decay': 0.0},
    ], lr=0.001)

def loss_fn(scores, labels, weights):
    return torch.nn.functional.cross_entropy(scores, labels, weight=weights, reduction='sum') / len(labels)

def batched_scores(model, x):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i+2048]) for i in range(0, len(x), 2048)])

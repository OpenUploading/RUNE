"""E11 normalized nonlinear residual."""
import torch
from . import nonlinear as original

def make_model(w,b,hidden,dropout,device):
    model=original.make_model(w,b,hidden,dropout,device)
    layers=list(model.residual.children())
    model.residual=torch.nn.Sequential(layers[0],torch.nn.LayerNorm(hidden),*layers[1:]).to(device)
    return model

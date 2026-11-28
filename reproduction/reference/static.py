"""Static-kernel ablation of the same-input temporal residual readout."""
import torch
from torch import nn
from .temporal import TemporalResidualWordExtractor


class StaticKernelParameters(nn.Module):
    """Nine learned values per channel; no dependence on signal or subject."""

    def __init__(self, num_channels):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(num_channels, 9))

    def forward(self, condition):
        if condition.shape[0] != self.raw.shape[0]:
            raise ValueError('Configured channel count differs')
        return self.raw


class StaticTemporalResidualWordExtractor(TemporalResidualWordExtractor):
    """Retain original FiLM and per-channel gain; learn time kernels separately for each channel."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.temporal_conditioner = StaticKernelParameters(self.num_channels)

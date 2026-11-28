"""Same-input temporal residual for the official MEG-XL word head.

Import after adding the pinned MEG-XL directory to sys.path. The original
training_step and contrastive loss can use this head without any changes.
"""
import math

import torch
from torch import nn

from brainstorm.evaluate_criss_cross_word_classification import CrissCrossWordEmbeddingExtractor


class TemporalResidualWordExtractor(CrissCrossWordEmbeddingExtractor):
    """Condition a smooth temporal weighting on each channel's MEG features.

The encoder remains noncausal and contextual. Learned positions describe
aggregation within its output slice, not isolated neural response latencies.
"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        subject_dim = self.subject_embedding.embedding_dim if self.use_subject_film else 0
        # Preserve the RNG state seen by subsequent data ordering and dropout.
        with torch.random.fork_rng(devices=[]):
            self.temporal_conditioner = nn.Sequential(
                nn.Linear(self.latent_dim + subject_dim, 32),
                nn.GELU(),
                nn.Linear(32, 9),
            )
            nn.init.zeros_(self.temporal_conditioner[-1].weight)
            nn.init.zeros_(self.temporal_conditioner[-1].bias)
        self.temporal_gain = nn.Parameter(torch.zeros(self.num_channels))
        centers = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float32)
        self.register_buffer('initial_center_logits', torch.logit(centers))
        width_fraction = (0.2 - 0.05) / (0.6 - 0.05)
        self.register_buffer('initial_width_logit', torch.tensor(math.log(width_fraction / (1.0 - width_fraction))))

    def temporal_pool(self, features, subject_idx=None):
        if features.ndim != 3 or features.shape[0] != self.num_channels or features.shape[2] != self.latent_dim:
            raise ValueError('Expected [configured channels, time, configured latent_dim]')
        if features.shape[1] < 1:
            raise ValueError('Cannot pool an empty word feature slice')
        mean = features.mean(dim=1)
        condition = mean
        if self.use_subject_film:
            subject = self._subject_conditioning(subject_idx, features.device)
            condition = torch.cat((condition, subject.expand(self.num_channels, -1)), dim=-1)
        raw_centers, raw_widths, mixture_logits = self.temporal_conditioner(condition).float().chunk(3, dim=-1)
        centers = torch.sigmoid(raw_centers + self.initial_center_logits)
        widths = 0.05 + 0.55 * torch.sigmoid(raw_widths + self.initial_width_logit)
        positions = torch.linspace(0.0, 1.0, features.shape[1], device=features.device, dtype=torch.float32)
        logits = -0.5 * ((positions[None, None, :] - centers[:, :, None]) / widths[:, :, None]).square()
        kernels = torch.softmax(logits, dim=-1)
        weights = (torch.softmax(mixture_logits, dim=-1)[:, :, None] * kernels).sum(dim=1)
        weighted = torch.einsum('ct,ctd->cd', weights.to(features.dtype), features)
        pooled = mean + torch.tanh(self.temporal_gain).to(mean.dtype)[:, None] * (weighted - mean)
        return pooled

    def forward(self, features, subject_idx=None):
        # Keep the official FiLM and projection verbatim after changing pooling.
        flat = self.temporal_pool(features, subject_idx).reshape(-1)
        if self.use_subject_film:
            subject_emb = self._subject_conditioning(subject_idx, flat.device)
            gamma_beta = self.subject_film(subject_emb)
            gamma, beta = gamma_beta.chunk(2, dim=-1)
            flat = flat * (1.0 + gamma) + beta
        return self.mlp(flat)

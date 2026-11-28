"""Factor the official word head's first projection along the channel axis.

The learned channel basis acts on contextual encoder features after the
original temporal mean and FiLM. Its axes are not localized brain sources.
"""
import torch
from torch import nn

from brainstorm.evaluate_criss_cross_word_classification import CrissCrossWordEmbeddingExtractor


class SpatialBottleneckWordExtractor(CrissCrossWordEmbeddingExtractor):
    def __init__(self, *args, spatial_rank=32, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(spatial_rank, int) or not 1 <= spatial_rank <= self.num_channels:
            raise ValueError('spatial_rank must be an integer between 1 and num_channels')
        self.spatial_rank = spatial_rank
        original = self.mlp[0]
        # Keep the original shared parameters and subsequent RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.channel_projection = nn.Linear(self.num_channels, spatial_rank, bias=False)
            nn.init.orthogonal_(self.channel_projection.weight)
            replacement = nn.Linear(spatial_rank * self.latent_dim, original.out_features)
            with torch.no_grad():
                replacement.bias.copy_(original.bias)
        self.mlp[0] = replacement

    def forward(self, features, subject_idx=None):
        if features.ndim != 3 or features.shape[0] != self.num_channels or features.shape[2] != self.latent_dim:
            raise ValueError('Expected [configured channels, time, configured latent_dim]')
        if features.shape[1] < 1:
            raise ValueError('Cannot pool an empty word feature slice')
        flat = features.mean(dim=1).reshape(-1)
        if self.use_subject_film:
            subject = self._subject_conditioning(subject_idx, flat.device)
            gamma, beta = self.subject_film(subject).chunk(2, dim=-1)
            flat = flat * (1.0 + gamma) + beta
        pooled = flat.reshape(self.num_channels, self.latent_dim)
        compressed = self.channel_projection(pooled.T).T.reshape(-1)
        return self.mlp(compressed)

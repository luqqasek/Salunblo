"""Few-shot conditional saliency; no subject lookup table or query gaze input.

Frozen ImageNet features can be cached. The learned set encoder consumes only
other screenshots and that person's fixations. IDs are used for grouping only.
"""

import torch
from torch import nn
import torch.nn.functional as F


class ConditionalSaliency(nn.Module):
    def __init__(self, channels=896, dim=64, embedding_dim=128):
        super().__init__()
        self.support_encoder = nn.Sequential(
            nn.Linear(channels * 2 + 64, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.query_encoder = nn.Sequential(
            nn.Conv2d(channels + 2, dim, 1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1), nn.GroupNorm(8, dim), nn.GELU()
        )
        self.population = nn.Conv2d(dim, 1, 1)
        self.film = nn.Linear(embedding_dim, dim * 2)
        self.personal_readout = nn.Conv2d(dim, 1, 1)
        self.spatial_bias = nn.Linear(embedding_dim, 64, bias=False)

    def forward(self, query, support, support_mask):
        # Support is a set: ordering the examples cannot change the embedding.
        encoded = self.support_encoder(support)
        weights = support_mask.to(encoded.dtype).unsqueeze(-1)
        embedding = (encoded * weights).sum(1) / weights.sum(1).clamp(min=1)
        present = support_mask.any(1).to(query.dtype)[:, None, None]
        h, w = query.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=query.device),
            torch.linspace(-1, 1, w, device=query.device),
            indexing="ij",
        )
        coords = torch.stack([xx, yy])[None].expand(len(query), -1, -1, -1)
        feature = self.query_encoder(torch.cat([query, coords], 1))
        feature = self.refine(
            F.interpolate(feature, scale_factor=2, mode="bilinear", align_corners=False)
        )
        population = self.population(feature).squeeze(1)
        gamma, beta = self.film(embedding).chunk(2, dim=1)
        # Residual conditioning: zero examples has an explicit population fallback.
        adapted = feature * gamma.tanh()[:, :, None, None] + beta[:, :, None, None]
        delta = self.personal_readout(F.gelu(adapted)).squeeze(1)
        bias = self.spatial_bias(embedding).view(-1, 1, 8, 8)
        delta = delta + F.interpolate(
            bias, size=delta.shape[-2:], mode="bilinear", align_corners=False
        ).squeeze(1)
        delta = delta * present

        def up(x):
            return F.interpolate(
                x[:, None], scale_factor=2, mode="bilinear", align_corners=False
            ).squeeze(1)

        return dict(
            logits=up(population + delta),
            population_logits=up(population),
            residual=delta,
            embedding=embedding,
        )


def conditional_loss(output, points, target, valid, reduction="mean"):
    """Per-person proper log-score + smoothed KL; padding has zero probability.

    An auxiliary population log-score trains the no-support branch. Each episode
    has equal weight irrespective of fixation count.
    """
    logp = F.log_softmax(
        output["logits"].float().masked_fill(~valid, -1e4).flatten(1), dim=1
    )
    pop = F.log_softmax(
        output["population_logits"].float().masked_fill(~valid, -1e4).flatten(1), dim=1
    )
    p, t = points.flatten(1), target.flatten(1)
    nll = -(p * logp).sum(1)
    kl = (t * (t.clamp(min=1e-8).log() - logp)).sum(1)
    pop_nll = -(p * pop).sum(1)
    reg = output["residual"].square().mean((1, 2))
    losses = 0.7 * nll + 0.3 * kl + 0.2 * pop_nll + 0.001 * reg
    metrics = dict(
        nll=nll.detach(),
        kl=kl.detach(),
        population_nll=pop_nll.detach(),
        personalization_gain_nats=(pop_nll - nll).detach(),
    )
    return (losses.mean() if reduction == "mean" else losses), metrics

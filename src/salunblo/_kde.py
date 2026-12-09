"""Cross-validate Gaussian KDE bandwidth with bounded memory and held-out images."""

import math
import torch
from ._progress import bar


class ImageLeaveOutKDE:
    def __init__(
        self,
        points,
        image_ids,
        device,
        uniform_log_density,
        query_batch=512,
        reference_batch=4096,
    ):
        self.xy = torch.as_tensor(points, dtype=torch.float32, device=device)
        self.ids = torch.as_tensor(image_ids, dtype=torch.long, device=device)
        _, inverse, counts = torch.unique(
            self.ids, return_inverse=True, return_counts=True
        )
        self.counts = len(self.ids) - counts[inverse]
        if len(self.ids) == 0 or (self.counts <= 0).any():
            raise ValueError("KDE CV requires fixations from at least two images")
        self.uniform = torch.as_tensor(
            uniform_log_density, dtype=torch.float64, device=device
        )
        self.query_batch, self.reference_batch = query_batch, reference_batch

    @torch.no_grad()
    def score(self, log_bandwidth, log_uniform):
        bandwidth, eps = 10**log_bandwidth, 10**log_uniform
        if not 0 < eps < 1 or bandwidth <= 0:
            raise ValueError("Invalid KDE bandwidth or uniform weight")
        n = len(self.xy)
        score = torch.zeros((), dtype=torch.float64, device=self.xy.device)
        blocks = math.ceil(n / self.query_batch) * math.ceil(n / self.reference_batch)
        with bar(
            total=blocks, desc="KDE image-held-out pairs (GPU)", unit="block"
        ) as progress:
            for start in range(0, n, self.query_batch):
                stop = min(start + self.query_batch, n)
                query = self.xy[start:stop]
                mass = torch.zeros(
                    len(query), dtype=torch.float64, device=self.xy.device
                )
                for ref in range(0, n, self.reference_batch):
                    points = self.xy[ref : ref + self.reference_batch]
                    # Direct differences avoid cancellation near coincident fixations.
                    distance = (query[:, None, 0] - points[None, :, 0]).square()
                    distance.add_((query[:, None, 1] - points[None, :, 1]).square())
                    distance.mul_(-0.5 / bandwidth**2).exp_()
                    distance.masked_fill_(
                        self.ids[start:stop, None]
                        == self.ids[None, ref : ref + self.reference_batch],
                        0,
                    )
                    mass.add_(distance.sum(1, dtype=torch.float64))
                    # Synchronization gives progress for completed GPU work, not queued kernels.
                    if self.xy.is_cuda:
                        torch.cuda.current_stream(self.xy.device).synchronize()
                    progress.update()
                density = mass / self.counts[start:stop] / (2 * math.pi * bandwidth**2)
                mixed = torch.logaddexp(
                    density.log() + math.log1p(-eps),
                    self.uniform[start:stop] + math.log(eps),
                )
                score.add_(mixed.sum())
        return score.item() / n / math.log(2)

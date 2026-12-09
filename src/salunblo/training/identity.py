"""Identity embeddings from verified training observers, with disjoint validation image groups."""

from collections import defaultdict
import hashlib
import random
import numpy as np
import torch
from torch.nn import functional as F


class IdentityBags:
    def __init__(self, corpus):
        self.c = corpus
        self.fit = {}
        self.holdout = {}
        self.by_source = defaultdict(list)
        self.excluded = []
        for person in sorted(corpus.by_subject):
            if corpus.subjects.get(person) != "train":
                continue
            groups = defaultdict(list)
            for i in corpus.by_subject[person]:
                r = corpus.records[i]
                if r["split"] != "train" or i in corpus.excluded_rows:
                    continue
                im = corpus.images[corpus.image_index[r["image_id"]]]
                groups[im.get("split_group", im["id"])].append(i)
            fit = []
            hold = []
            for g, indices in sorted(groups.items()):
                # Same image group has the same partition for every person.
                dest = (
                    hold
                    if int(hashlib.sha256(g.encode()).hexdigest()[:8], 16) % 5 == 0
                    else fit
                )
                dest.append(indices[0])
            if len(fit) < 10 or len(hold) < 5:
                self.excluded.append(
                    dict(
                        person=person,
                        fit_groups=len(fit),
                        holdout_groups=len(hold),
                        reason="requires >=10 fit and >=5 holdout image groups",
                    )
                )
                continue
            self.fit[person] = fit
            self.holdout[person] = hold
            self.by_source[person.split(":")[0]].append(person)
        self.people = sorted(self.fit)
        self.labels = {p: i for i, p in enumerate(self.people)}
        if len(self.people) < 2:
            raise ValueError("Too few verified training people for identity training")

    def batch(self, seed, source, people=8):
        rng = random.Random(seed)
        selected = rng.sample(
            self.by_source[source], min(people, len(self.by_source[source]))
        )
        if len(selected) < 2:
            raise ValueError("At least two people per source required")
        bags = []
        labels = []
        for person in selected:
            indices = rng.sample(self.fit[person], 10)
            bags.extend([indices[:5], indices[5:]])
            labels.extend([self.labels[person]] * 2)
        return torch.from_numpy(
            np.array(self.c.descriptors[bags], dtype=np.float32)
        ), torch.tensor(labels)


def identity_loss(encoder, classifier, bags, labels):
    embedding = encoder(bags).mean(1)
    z = F.normalize(embedding, dim=1)
    logits = z @ z.T / 0.15
    logits = logits.masked_fill(
        torch.eye(len(z), device=z.device, dtype=torch.bool), -1e4
    )
    # Exactly two disjoint bags per person; negatives come from the same dataset.
    positive = torch.arange(len(z), device=z.device) ^ 1
    ce = F.cross_entropy(classifier(embedding), labels)
    contrastive = F.cross_entropy(logits, positive)
    loss = ce + 0.2 * contrastive
    return loss, dict(
        identity_ce=float(ce.detach()),
        contrastive=float(contrastive.detach()),
        accuracy=float(
            (classifier(embedding).argmax(1) == labels).float().mean().detach()
        ),
    )


@torch.no_grad()
def retrieval(encoder, bags, limit=0):
    encoder.eval()
    rows = []
    device = next(encoder.parameters()).device
    for source, people in sorted(bags.by_source.items()):
        people = people[:limit] if limit else people
        gallery = []
        probe = []
        for person in people:
            for pool, out in [(bags.fit, gallery), (bags.holdout, probe)]:
                indices = random.Random(123).sample(pool[person], 5)
                x = torch.from_numpy(
                    np.array(bags.c.descriptors[indices], dtype=np.float32)
                ).to(device)
                out.append(F.normalize(encoder(x).mean(0), dim=0))
        scores = torch.stack(probe) @ torch.stack(gallery).T
        rank = (scores.argsort(1, descending=True).argsort(1).diag() + 1).float()
        rows.append(
            dict(
                dataset=source,
                people=len(people),
                top1=float((rank == 1).float().mean()),
                top3=float((rank <= 3).float().mean()),
                mrr=float((1 / rank).mean()),
                chance=1 / len(people),
            )
        )
    return rows

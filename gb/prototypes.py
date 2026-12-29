"""Frozen prototypes built from previous-epoch embeddings."""

import torch
import torch.nn.functional as F


@torch.no_grad()
def build(z, kind):
    # z: 100 classes x 450 training features x 128
    k = 1 if kind == "center" else (3 if kind == "fixed" else 4)
    means = z.mean(1, keepdim=True)
    row = torch.arange(len(z), device=z.device)
    if k > 1:
        # Deterministic farthest-first seeds, followed by Lloyd updates.
        for i in range(k):
            far = torch.cdist(z, means).amin(2).argmax(1)
            new = z[row, far][:, None]
            means = new if i == 0 else torch.cat([means, new], 1)
    for _ in range(6):
        lab = torch.cdist(z, means).argmin(2)
        mask = (lab[:, None] == torch.arange(k, device=z.device)[None, :, None]).float()
        count = mask.sum(-1)
        means = (mask @ z) / count.clamp_min(1)[..., None]
    groups = []
    if k == 4:
        # Bottom-up merge low-gain or undersupported neighboring balls.
        for cls in range(100):
            cells = [z[cls][lab[cls] == j] for j in range(k)]
            cells = [t for t in cells if len(t)]
            while len(cells) > 1:
                costs = []
                for i, a in enumerate(cells):
                    for j, b in enumerate(cells[:i]):
                        gap = (
                            (a.mean(0) - b.mean(0)).square().sum()
                            * len(a)
                            * len(b)
                            / (len(a) + len(b))
                        )
                        within = sum((t - t.mean(0)).square().sum() for t in (a, b))
                        costs.append(
                            (
                                (
                                    float(gap / (gap + within + 1e-8))
                                    if min(len(a), len(b)) >= 30
                                    else -1
                                ),
                                i,
                                j,
                            )
                        )
                gain, i, j = min(costs)
                if gain >= 0.09:
                    break
                cells[j] = torch.cat([cells[j], cells.pop(i)])
            groups.extend((cls, t) for t in cells)
    else:
        groups = [
            (c, z[c][lab[c] == j])
            for c in range(100)
            for j in range(k)
            if count[c, j] > 0
        ]
    labels = torch.tensor([c for c, t in groups], device=z.device)
    p = F.normalize(torch.stack([t.mean(0) for c, t in groups]), dim=1)
    r = torch.stack([(t - q).norm(dim=1).mean() for (_, t), q in zip(groups, p)])
    gap = torch.cdist(p, p)
    overlap = (1 - gap / (r[:, None] + r[None, :] + 1e-6)).clamp(0, 1)
    return p, labels, overlap, labels.bincount()[labels].float().log()


def prototype_loss(z, v, bank, kind):
    if kind == "supcon":
        eye = torch.eye(len(v), device=v.device, dtype=torch.bool)
        same = (v[:, None] == v) & ~eye
        scores = (z @ z.T / 0.12).masked_fill(eye, -1e4).log_softmax(1)
        return -(scores * same).sum() / same.sum().clamp_min(1)
    p, c, over, lognum = bank
    sim = z @ p.T
    same = v[:, None] == c
    pos = sim.masked_fill(~same, -2).argmax(1)
    best = sim.gather(1, pos[:, None])
    if kind == "center":
        return (1 - best).mean()
    neg = sim / 0.12 - lognum
    if kind == "overlap":
        neg = neg + torch.log1p(2 * over[pos])
    return (
        torch.logsumexp(
            torch.cat([best / 0.12, neg.masked_fill(same, -1e4)], 1), 1
        ).mean()
        - best.mean() / 0.12
    )

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.datasets import CIFAR100


def batch(ids, aug):
    u = x[ids].float() / 255
    if aug:
        u = F.pad(u.permute(0, 3, 1, 2), (4,) * 4, mode="reflect").permute(0, 2, 3, 1)
        i = torch.arange(len(ids), device="cuda")[:, None, None]
        p = torch.arange(32, device="cuda")
        off = torch.randint(9, (2, len(ids), 1, 1), device="cuda")
        q = torch.where(torch.rand(len(ids), 1, 1, device="cuda") < 0.5, p, 31 - p)
        u = u[i, p[:, None] + off[0], q + off[1]]
    return (u.permute(0, 3, 1, 2) - 0.5) / 0.25, y[ids]


def conv(i, o, k=3, s=1, g=1):
    return nn.Sequential(
        nn.Conv2d(i, o, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(o)
    )


class Stage(nn.Module):
    def __init__(self, d, n, kind):
        super().__init__()
        self.kind = kind
        self.local = conv(d, d, g=d)
        self.norm = nn.LayerNorm(d)
        self.map = nn.Sequential(
            nn.Conv2d(d, 3 * n, 1), nn.Conv2d(3 * n, 3 * n, 3, padding=1, groups=3 * n)
        )
        self.mix = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.post = conv(d, d, g=d)
        self.ff = nn.Sequential(conv(d, 4 * d, 1), nn.GELU(), conv(4 * d, d, 1))
        self.scale = nn.Parameter(torch.full((1, d, 1, 1), 0.1))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 100))

    def forward(self, x):
        x = x + self.local(x)
        u = self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        a, b, c = self.map(u).flatten(2).chunk(3, 1)
        # Same write and read maps in all variants; only state values vary.
        values = u
        state = (a.softmax(-1) * b) @ values.flatten(2).transpose(1, 2)
        v, g = self.mix(state).chunk(2, -1)
        hidden = self.out(v * F.silu(g))
        x = x + self.scale * (hidden.transpose(1, 2) @ c).reshape_as(x)
        x = x + self.post(x)
        return x + self.ff(x), self.head(hidden.mean(1))


class Mini(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.down = nn.ModuleList(
            [
                nn.Sequential(conv(3, 24), nn.GELU(), conv(24, 48, s=2), nn.GELU()),
                nn.Sequential(conv(48, 80, s=2), nn.GELU()),
                nn.Sequential(conv(80, 128, s=2), nn.GELU()),
            ]
        )
        self.stages = nn.ModuleList(
            [Stage(48, 16, "base"), Stage(80, 8, kind), Stage(128, 4, "base")]
        )
        self.final = nn.Linear(128, 100)
        self.logits = nn.Parameter(torch.zeros(4))

    def forward(self, x):
        ys = []
        for down, stage in zip(self.down, self.stages):
            x, y = stage(down(x))
            ys.append(y)
        ys.append(self.final(x.mean((2, 3))))
        return (torch.stack(ys) * self.logits.softmax(0)[:, None, None]).sum(
            0
        ), F.normalize(x.float().mean((2, 3)), dim=1)

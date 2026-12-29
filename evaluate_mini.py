from gb.data import split, data_dir
import torch, csv, math
from gb.mini import Mini, CIFAR100
from pathlib import Path

p = Path("outputs/mini")
d = CIFAR100(data_dir, train=True, download=False)
v = split("cpu")[:, 450:].flatten()
x = torch.from_numpy(d.data)[v].cuda()
y = torch.tensor(d.targets)[v].cuda()
net = Mini("base").cuda().to(memory_format=torch.channels_last).eval()
a = {}
with torch.inference_mode(), (p / "summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "model",
            "epoch",
            "top1_pct",
            "top5_pct",
            "macro_f1_pct",
            "last5_pct",
            "minutes",
        ]
    )
    for m in ["ball", "ce", "supcon", "stop"]:
        t = list(csv.DictReader((p / (m + ".csv")).open()))
        ck = torch.load(p / (m + ".pt"), weights_only=True, map_location="cpu")
        net.load_state_dict(ck["model"])
        pred = torch.cat(
            [
                net((u.permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.25)[0]
                for u in x.split(128)
            ]
        )
        a[m] = pred.argmax(1) == y
        print(m, a[m].sum().item(), ck["cm"].diag().sum().item())
        r = t[ck["epoch"] - 1]
        w.writerow(
            [
                m,
                ck["epoch"],
                *[round(100 * float(r[i]), 3) for i in ("top1", "top5", "macro_f1")],
                round(sum(float(i["top1"]) for i in t[-5:]) * 20, 3),
                round(sum(float(i["seconds"]) for i in t) / 60, 2),
            ]
        )
with (p / "paired.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        ["control", "ball_only_correct", "control_only_correct", "mcnemar_exact"]
    )
    for m in ["ce", "supcon", "stop"]:
        b = (a["ball"] & ~a[m]).sum().item()
        c = (~a["ball"] & a[m]).sum().item()
        row = [
            m,
            b,
            c,
            min(
                1,
                2
                * sum(math.comb(b + c, i) for i in range(min(b, c) + 1))
                / 2 ** (b + c),
            ),
        ]
        print(row)
        w.writerow(row)

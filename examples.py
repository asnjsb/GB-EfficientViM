from gb.data import split, data_dir
from gb.mini import Mini, CIFAR100
import torch, matplotlib.pyplot as plt

d = CIFAR100(data_dir, train=True)
idx = split("cpu")[:, 450:].flatten()
idx = idx[::50]
x = torch.from_numpy(d.data)[idx]
y = torch.tensor(d.targets)[idx]
pred = []
for k in ["ce", "ball"]:
    net = Mini("base").eval()
    net.load_state_dict(
        torch.load("outputs/mini/" + k + ".pt", map_location="cpu", weights_only=True)[
            "model"
        ]
    )
    with torch.no_grad():
        pred.append(
            net((x.permute(0, 3, 1, 2).float() / 255 - 0.5) / 0.25)[0].argmax(1)
        )
fig, ax = plt.subplots(2, 3, figsize=(5, 4.6), layout="constrained")
for row in range(2):
    for a, i in zip(
        ax[row], torch.where((pred[row] != y) & (pred[1 - row] == y))[0][:3]
    ):
        a.imshow(x[i], interpolation="nearest")
        a.axis("off")
        t = [d.classes[int(z[i])] for z in [y, *pred]]
        print(t)
        a.set_title(
            t[0] + "\n" + t[1] + " → " + t[2],
            fontsize=9,
            color=["#155572", "#8e3a23"][row],
        )
fig.savefig("outputs/examples.png", dpi=220)

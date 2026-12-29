"""Recreate the validation curves from recorded Mini logs."""

from pathlib import Path
import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
for k, label, color, ls in [
    ("ce", "Cross-entropy", "#72767a", "--"),
    ("stop", "Stop gradient", "#c05628", ":"),
    ("ball", "Dual-view GB", "#126684", "-"),
]:
    with open("results/mini/" + k + ".csv") as f:
        rows = list(csv.DictReader(f))
    for ax, key in zip(axes, ["top1", "balls_per_view"]):
        if key == "balls_per_view" and k == "ce":
            continue
        ax.plot(
            [int(r["epoch"]) for r in rows],
            [float(r[key]) * (100 if key == "top1" else 1) for r in rows],
            ls,
            label=label,
            color=color,
            lw=2,
        )
for ax, title in zip(axes, ["Validation Top-1 (%)", "Mean balls per view"]):
    ax.set(title=title, xlabel="Epoch", xticks=[1, 5, 10, 15, 20])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
Path("docs").mkdir(exist_ok=True)
fig.savefig("docs/mini.png", dpi=145)

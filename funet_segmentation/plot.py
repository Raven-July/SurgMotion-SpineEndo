"""Regenerate the loss figure from saved epoch records."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot(out):
    with (out / "train_logs/epochs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(r["epoch"]) for r in rows]
    best = max(rows, key=lambda r: float(r["val_iou"]))
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for key, label, color in [("train_loss", "Train", "#176498"),
                              ("val_loss", "Validation", "#c44927")]:
        ax.plot(epochs, [float(r[key]) for r in rows], "o-", ms=4, color=color, label=label)
    ax.axvline(int(best["epoch"]), color="#63716d", ls="--",
               label="Best validation IoU: epoch " + best["epoch"])
    ax.set(xlabel="Epoch", ylabel="Composite loss", title="Funet   /   Frozen SurgMotion ViT-L + MaskFormer")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if len(epochs) <= 24:
        ax.set_xticks(epochs)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=True, framealpha=1, edgecolor="none")
    fig.savefig(out / "results/loss.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))

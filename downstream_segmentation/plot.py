"""Plot each measured quantity; historical runs may lack training metrics."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot(out, metrics=("loss", "dice", "mae")):
    with (out / "train_logs/epochs.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(r["epoch"]) for r in rows]
    selection = "val_map" if "val_map" in rows[0] else "val_iou" if "val_iou" in rows[0] else "val_dice"
    best = max(rows, key=lambda r: float(r[selection]))
    names = {"map": "Instance mask AP50-95", "loss": "Composite loss", "dice": "Dice", "mae": "Mean absolute error"}
    for metric in metrics:
        fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
        for split, label, color in [("train", "Train", "#176498"),
                                    ("val", "Validation", "#c44927")]:
            key = split + "_" + metric
            if key in rows[0]:
                ax.plot(epochs, [float(r[key]) for r in rows], "o-", ms=4, color=color, label=label)
        best_epoch = int(best["epoch"])
        ax.axvline(best_epoch, color="#63716d", ls="--", lw=1.1,
                   label=f"Selected epoch {best_epoch}")
        value = float(best["val_" + metric])
        ax.scatter([best_epoch], [value], s=75, color="#c44927", edgecolor="white", zorder=3)
        ax.set(xlabel="Epoch", ylabel=names[metric])
        ax.set_title(f"{names[metric]}    /    Validation at epoch {best_epoch}: {value:.4f}",
                     loc="left", pad=12)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if len(epochs) <= 24:
            ax.set_xticks(epochs)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=3, frameon=False)
        if "train_" + metric not in rows[0]:
            ax.text(1, 1.035, "Train series unavailable", ha="right", color="#555e68",
                    transform=ax.transAxes, fontsize=9)
        fig.savefig(out / ("results/" + metric + ".png"), dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]), sys.argv[2:] or ("loss", "dice", "mae"))

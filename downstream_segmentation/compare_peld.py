"""Verify both frozen PELD runs and compare predictions with the same ground truth."""

import csv
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.patches import Patch
from PIL import Image

from downstream_segmentation.instance_metrics import ap
from downstream_segmentation.train import save_csv

matplotlib.use("Agg")


def verify(folder):
    res = folder / "results"
    report = json.loads((res / "test.json").read_text())
    cfg = yaml.safe_load((folder / "config.yaml").read_text())
    with (folder / "train_logs/epochs.csv").open() as stream:
        logs = list(csv.DictReader(stream))
    assert len(logs) == cfg["optimization"]["num_epochs"]
    assert all(np.isfinite(float(v)) for r in logs for v in r.values())
    winner = max(logs, key=lambda r: float(r["val_map"]))
    assert int(winner["epoch"]) == report["best_epoch"]
    for name, e in (("best", report["best_epoch"]), ("latest", len(logs))):
        state = torch.load(
            folder / "checkpoints" / (name + ".pt"),
            map_location="cpu",
            weights_only=True,
        )
        assert state["epoch"] == e
        assert {int(v["step"]) for v in state["opt"]["state"].values()} == {31 * e}
    arr = dict(np.load(res / "instances.npz"))
    assert list(arr["ids"]) == (folder / "Test.txt").read_text().splitlines()
    assert len(arr["ids"]) == 60 and (arr["labels"] >= 0).sum() == 164
    assigned = arr["prob"].argmax(-1)
    classes = arr["prob"][:, :, :4].argmax(-1)
    for k, key in enumerate(cfg["classes"]):
        gt = (arr["gt"].astype(bool) & (arr["labels"] == k)[:, :, None, None]).any(1)
        pred = (arr["masks"] & (assigned == k)[:, :, None, None]).any(1)
        assert np.array_equal(pred, arr["semantic"][:, k])
        expected = report["classes"][key]
        assert np.isclose(
            2 * (gt & pred).sum() / (gt.sum() + pred.sum()), expected["dice"]
        )
        matches = []
        for i, ident in enumerate(arr["ids"]):
            true = arr["gt"][i, arr["labels"][i] == k].astype(bool)
            for j in np.where(classes[i] == k)[0]:
                mask = arr["masks"][i, j]
                if mask.any():
                    iou = (mask & true).sum((1, 2)) / (mask | true).sum((1, 2))
                    matches.append((arr["scores"][i, j], ident, iou))
        assert np.isclose(
            np.mean(ap(matches, int((arr["labels"] == k).sum()))), expected["map"]
        )
    print(folder.name, "PASS", report["best_epoch"], report["test"])
    return cfg, report, logs, arr


def compare(first, second):
    ca, ra, la, a = verify(first)
    cb, rb, lb, b = verify(second)
    assert ra["init_hash"] == rb["init_hash"]
    for cfg in (ca, cb):
        cfg.pop("sha256")
        cfg["model"].pop("checkpoint")
    assert ca == cb
    for name in ("Train.txt", "Valid.txt", "Test.txt", "split.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    for name in ("ids", "labels", "gt"):
        assert np.array_equal(a[name], b[name])
    dest = second / "results"
    keys = ["macro", *ca["classes"]]
    rows = []
    fig, axs = plt.subplots(2, 2, figsize=(12.6, 8.4), layout="constrained")
    fig.suptitle(
        "PELD    /    Frozen ViT-L     •     Instance and semantic evaluation",
        fontsize=17,
        weight="bold",
    )
    for key in keys:
        x, y = [r["test"] if key == "macro" else r["classes"][key] for r in (ra, rb)]
        for metric in ["map", "ap50", "ap75", "dice", "iou", "mae"]:
            rows.append(
                dict(
                    category=key,
                    metric=metric,
                    official=x[metric],
                    adapted=y[metric],
                    delta=y[metric] - x[metric],
                )
            )
    save_csv(dest / "paired.csv", rows)
    for col, (metric, name) in enumerate(
        [("map", "Instance mask AP50–95"), ("dice", "Semantic Dice")]
    ):
        for idx, (logs, r, label, color) in enumerate(
            [(la, ra, "F01  Official", "#36577b"), (lb, rb, "F02  Adapted", "#008775")]
        ):
            ax = axs[0, col]
            curve = [float(t["val_" + metric]) for t in logs]
            ax.plot(range(1, len(logs) + 1), curve, label=label, color=color, lw=2)
            i = r["best_epoch"]
            ax.scatter(i, curve[i - 1], color=color, edgecolors="white", s=75, zorder=3)
            ax.set(
                title="Validation  /  " + name,
                xlabel="Epoch  •  dot marks best validation AP",
            )
            ax.set_xticks([1, 5, 10, 15, 20])
            ax.legend(frameon=False)
            ax = axs[1, col]
            values = [r["test"][metric], *[r["classes"][k][metric] for k in keys[1:]]]
            bars = ax.barh(np.arange(5) + 0.33 * (idx - 0.5), values, 0.31, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
            ax.set_yticks(
                range(5),
                ["Macro", "0  Adipose", "1  Bone", "2  Lig. flavum", "3  Nerve"],
            )
            ax.set_title("Test  /  " + name)
        axs[1, col].invert_yaxis()
        axs[1, col].set_xlim(0, axs[1, col].get_xlim()[1] * 1.16)
    for ax in axs.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
    fig.savefig(dest / "comparison.png", dpi=155)
    plt.close(fig)
    # Deterministic examples selected solely by GT: include repeated-class cases.
    repeated = [
        i for i, y in enumerate(a["labels"]) if len(set(y[y >= 0])) < (y >= 0).sum()
    ]
    selected = list(dict.fromkeys(repeated[:2] + list(range(0, len(a["ids"]), 13))))[:5]
    colors = ["#ff9c49", "#70d4ff", "#d3f350", "#ed83f1"]
    fig, axes = plt.subplots(len(selected), 4, figsize=(11, 3 * len(selected)))
    fig.subplots_adjust(
        top=0.925, bottom=0.025, left=0.06, right=0.99, hspace=0.10, wspace=0.04
    )
    for row, i in enumerate(selected):
        image = (
            Image.open(Path(ca["data"]) / "images" / (a["ids"][i] + ".jpg"))
            .convert("RGB")
            .resize((224, 224))
        )
        for j, ax in enumerate(axes[row]):
            ax.imshow(image)
            if row == 0:
                ax.set_title(
                    ["Frame", "Ground truth", "F01  Official", "F02  Adapted"][j],
                    weight="bold",
                )
            if j == 0:
                ax.set_ylabel(a["ids"][i])
            else:
                data = a if j < 3 else b
                labels = data["labels"][i] if j == 1 else data["prob"][i].argmax(-1)
                masks = data["gt"][i] if j == 1 else data["masks"][i]
                idx = 0
                for k, mask in zip(labels, masks):
                    if 0 <= k < 4 and mask.any():
                        idx += 1
                        ax.contour(
                            mask, levels=[0.5], colors=[colors[k]], linewidths=1.1
                        )
                        y, x = np.where(mask)
                        ax.text(
                            x.mean(),
                            y.mean(),
                            f"{k}.{idx}",
                            ha="center",
                            fontsize=7,
                            bbox=dict(
                                facecolor=colors[k],
                                alpha=0.9,
                                edgecolor="none",
                                pad=1.3,
                            ),
                        )
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(
        "PELD    /    Instance contours     •     label = class ID . instance number",
        fontsize=15,
        weight="bold",
    )
    fig.legend(
        handles=[
            Patch(color=c, label=f"{k}   {n}")
            for k, (c, n) in enumerate(zip(colors, ca["classes"]))
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.969),
        ncol=4,
        frameon=False,
    )
    fig.savefig(dest / "examples.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))

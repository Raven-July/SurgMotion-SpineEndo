"""Compare original frames to exact evaluation masks on the model's pixel grid."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle
from PIL import Image

from downstream_segmentation.datasets import build

COLORS = np.array([[0, 0, 0], [1, .29, .12], [.16, .63, 1], [.04, .84, .60]])
TITLES = {"good": "High overlap", "poor": "Low overlap", "empty_fp": "Empty GT / false positive"}


def choose(rows, excluded=None):
    """Prefer different time points. Numeric separation is not patient separation."""
    used, groups = [], {}
    def pick(candidates, count):
        result = []
        for gap in [12, 6, 1]:
            for r in candidates:
                k = int(r["frame"])
                if r["frame"] == excluded or any(abs(k - prev) < gap for prev in used):
                    continue
                used.append(k)
                result.append(r)
                if len(result) == count:
                    return result
        return result

    pos = [r for r in rows if r["gt_px"]]
    groups["good"] = pick(sorted(pos, key=lambda r: -r["dice"]), 6)
    misses = [r for r in pos if r["pred_px"] == 0]
    partial = [r for r in pos if .05 < r["dice"] < .6]
    groups["poor"] = (pick(sorted(misses, key=lambda r: -r["gt_px"]), 3)
                      + pick(sorted(partial, key=lambda r: r["dice"]), 3))
    fp = [r for r in rows if not r["gt_px"] and r["pred_px"]]
    groups["empty_fp"] = pick(sorted(fp, key=lambda r: -r["pred_px"]), 6)
    return groups


def panel(path, records, title, ds, gt, pred, epoch, dpi):
    n = len(records)
    h = 1.24 + n * 3.32
    fig = plt.figure(figsize=(12.4, h), facecolor="white")
    def text(x, y, label, size=11, color="#172d41", weight="normal"):
        fig.text(x/12.4, 1-y/h, label, fontsize=size, color=color,
                 fontweight=weight, va="center")
    text(.22, .28, title, 17, weight="bold")
    text(.23, .59, f"Frozen ViT-L   /   MaskFormer     •     Test     •     Epoch {epoch}", 10)
    for i, (label, code) in enumerate([("Overlap", 3), ("Missed", 2), ("False positive", 1)]):
        x = [6.97, 8.6, 10.12][i]
        fig.add_artist(Rectangle((x/12.4, 1-.44/h), .16/12.4, .16/h,
                                 transform=fig.transFigure, color=COLORS[code]))
        text(x+.23, .36, label, 10)
    for c, label in enumerate(["Original", "Ground truth", "Prediction", "Error overlay"]):
        text(.22 + 3.02*c, .99, label, 12, weight="bold")
    for j, r in enumerate(records):
        i = r["index"]
        with Image.open(ds.frames[i]) as image:
            rgb = np.asarray(image.convert("RGB"))
        code = gt[i].astype(int)*2 + pred[i].astype(int)
        overlay = np.ones((*code.shape, 4))
        overlay[:, :, :3] = COLORS[code]
        overlay[:, :, 3] = np.where(code == 0, 0, np.where(code == 3, .64, .91))
        y = 1.2 + j * 3.32
        for c, data in enumerate([rgb, gt[i], pred[i], rgb]):
            ax = fig.add_axes([(.22+3.02*c)/12.4, 1-(y+2.94)/h, 2.94/12.4, 2.94/h])
            ax.imshow(data, cmap="gray", vmin=0, vmax=1, extent=[0,1,0,1],
                      interpolation="nearest" if c in (1, 2) else "antialiased")
            if c == 3:
                ax.imshow(overlay, extent=[0,1,0,1], interpolation="nearest")
            ax.axis("off")
        text(.22, y+3.11, r["frame"] + "   /   " + TITLES[r["group"]], 10, weight="bold")
        text(4.28, y+3.11, f'Dice  {r["dice"]:.4f}       MAE  {r["mae"]:.4f}', 10)
        text(8.48, y+3.11, f'FP  {r["fp_px"]:,} px      FN  {r["fn_px"]:,} px', 10)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def main(out):
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    ds = build(cfg, "Test")
    res = out / "results"
    dest = res / "visualizations"
    dest.mkdir(exist_ok=True)
    epoch = json.loads((res / "test.json").read_text())["best_epoch"]
    data = np.load(res / "replay_masks.npz")
    gt, pred = data["gt"], data["pred"]
    with (res / "test_frames.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["frame"] for r in rows] == list(data["ids"]) == [p.stem for p in ds.frames]
    stats = [dict(index=i, frame=r["frame"], dice=float(r["dice"]), mae=float(r["mae"]),
                  gt_px=int(g.sum()), pred_px=int(p.sum()), fp_px=int((p & ~g).sum()),
                  fn_px=int((g & ~p).sum())) for i, (r, g, p) in enumerate(zip(rows, gt, pred))]
    groups = choose(stats, cfg.get("exclude_test_frame", "012801" if "dataset" not in cfg else None))
    selected = []
    for key, cases in groups.items():
        if not cases:
            continue
        folder = dest / key
        folder.mkdir(exist_ok=True)
        for r in cases:
            r["group"] = key
            selected.append(r)
            panel(folder / (r["frame"] + ".png"), [r], TITLES[key], ds, gt, pred, epoch, 175)
        panel(dest / (key + ".png"), cases, TITLES[key], ds, gt, pred, epoch, 115)
    with (dest / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    examples = [g[0] for g in groups.values() if g]
    panel(dest / "overview.png", examples, "Segmentation review", ds, gt, pred, epoch, 104)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

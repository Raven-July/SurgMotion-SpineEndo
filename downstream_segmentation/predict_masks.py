"""Replay the held-out split, compare every Dice/IoU to the run and save masks."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from downstream_segmentation.datasets import build
from downstream_segmentation.train import load_encoder, MaskFormerSegmentationHead


@torch.no_grad()
def replay(out):
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    res = out / "results"
    report = json.loads((res / "test.json").read_text())
    with (res / "test_frames.csv").open() as stream:
        original = list(csv.DictReader(stream))
    ds = build(cfg, "Test")
    assert len(ds) == report["count"] == len(original)
    encoder = load_encoder(cfg)
    state = torch.load(out / "checkpoints/best.pt", map_location="cpu", weights_only=True)
    assert state["epoch"] == report["best_epoch"]
    kw = cfg["head"].copy()
    if kw.pop("type") != "maskformer":
        raise ValueError("Expected MaskFormer")
    head = MaskFormerSegmentationHead(embed_dim=encoder.embed_dim, **kw)
    head.load_state_dict(state["head"], strict=True)
    head.cuda().eval()
    masks, ids = [], []
    for images, target, names in DataLoader(ds, batch_size=cfg["optimization"]["batch_size"],
                                            num_workers=cfg["workers"]):
        pred = head(encoder(images.cuda()))["logits"].sigmoid() > cfg["threshold"]
        masks.append(torch.cat([target.bool(), pred.cpu()], 1))
        ids.extend(names)
    assert ids == [r["frame"] for r in original]
    pair = torch.cat(masks).numpy()
    gt, pred = pair[:, 0], pair[:, 1]
    tp = (gt & pred).sum((1, 2))
    union = (gt | pred).sum((1, 2))
    iou = np.where(union == 0, 1., tp / np.maximum(union, 1))
    for key, values in [("iou", iou), ("dice", 2 * iou / (1 + iou))]:
        if key not in original[0]:
            continue
        errors = np.abs(values - [float(r[key]) for r in original])
        print(key, "max difference", errors.max())
        if errors.max() > 1e-6:
            raise ValueError("Replay mismatch at " + ids[errors.argmax()])
    np.savez_compressed(res / "replay_masks.npz", ids=ids, gt=gt, pred=pred)
    print("Verified", len(ids), "frames, checkpoint epoch", state["epoch"])


if __name__ == "__main__":
    replay(Path(sys.argv[1]))

"""Replay the held-out split, compare every Dice/IoU to the run and save masks."""
import csv
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from downstream_segmentation.train import encode, load_encoder, MaskFormerSegmentationHead


@torch.no_grad()
def replay(out):
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    res = out / "results"
    report = json.loads((res / "test.json").read_text())
    with (res / "test_frames.csv").open() as stream:
        original = list(csv.DictReader(stream))
    assert report["count"] == len(original)
    torch.manual_seed(cfg["seed"])
    encoder = load_encoder(cfg)
    state = torch.load(out / "checkpoints/best.pt", map_location="cpu", weights_only=True)
    assert state["epoch"] == report["best_epoch"]
    kw = cfg["head"].copy()
    if kw.pop("type") != "maskformer":
        raise ValueError("Expected MaskFormer")
    head = MaskFormerSegmentationHead(embed_dim=encoder.embed_dim, **kw)
    head.load_state_dict(state["head"], strict=True)
    head.cuda().eval()
    # Match train.epoch: cache the frozen features first and gather batches by index.
    # Streaming encoder outputs straight into the head can flip pixels at threshold.
    # encode writes Test.txt, so direct that side effect away from the original split.
    with TemporaryDirectory(dir=out / "train_logs") as tmp:
        features, target, ids = encode(cfg, encoder, "Test", Path(tmp))
    assert ids == [r["frame"] for r in original]
    masks = []
    for indices in torch.arange(len(ids)).split(cfg["optimization"]["batch_size"]):
        logits = head([features[indices]])["logits"]
        masks.append((logits.sigmoid() > cfg["threshold"]).cpu())
    gt = target[:, 0].bool().cpu().numpy()
    pred = torch.cat(masks)[:, 0].numpy()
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

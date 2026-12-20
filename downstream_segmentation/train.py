"""Single-GPU frozen SurgMotion probing for binary segmentation."""
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from downstream_segmentation.datasets import build
from evals.image_classification_frozen.models import init_module
from evals.segmentation_frozen.eval import CosineWDSchedule, WarmupCosineLRSchedule
from evals.segmentation_frozen.losses import BinarySegmentationLoss
from evals.segmentation_frozen.metrics import compute_binary_segmentation_metrics
from src.models.segmentation import MaskFormerSegmentationHead


def load_encoder(cfg):
    """Reject the upstream wrapper's silent fallback for missing/mismatched keys."""
    m = cfg["model"]
    path = m["checkpoint"]
    with open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != cfg["sha256"]:
            raise ValueError("Wrong checkpoint digest")
    encoder = init_module(m["module_name"], "cuda", cfg["size"], path,
                          m["pretrain_kwargs"], m["wrapper_kwargs"])
    expected = torch.load(path, map_location="cpu", weights_only=True)["encoder"]
    # Match vit_encoder_segmentation's distributed/backbone name normalization.
    normalized = {k.replace("module.", "").replace("backbone.", ""): v
                  for k, v in expected.items()}
    if len(normalized) != len(expected):
        raise ValueError("Checkpoint key collision")
    expected = normalized
    actual = encoder.state_dict()
    if actual.keys() != expected.keys() or any(
        not torch.equal(t.cpu(), expected[k]) for k, t in actual.items()
    ):
        raise ValueError("Encoder tensor mismatch")
    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise RuntimeError("Encoder must be frozen")
    print("Verified frozen encoder:", len(actual), "tensors")
    return encoder


@torch.no_grad()
def encode(cfg, encoder, split, out):
    # Deterministic transforms + frozen eval-mode ViT allow exact FP32 reuse.
    ds = build(cfg, split)
    if len(ds) != cfg["counts"][split]:
        raise ValueError(f"Unexpected split size: {split} {len(ds)}")
    loader = DataLoader(ds, batch_size=cfg["optimization"]["batch_size"],
                        num_workers=cfg["workers"], pin_memory=True)
    features, labels, ids = [], [], []
    for i, (images, masks, names) in enumerate(loader):
        features.append(encoder(images.cuda(non_blocking=True))[0])
        labels.append(masks.cuda(non_blocking=True))
        ids.extend(names)
        if i % 25 == 0:
            print("Encoding", split, len(ids), "/", len(ds))
    (out / (split + ".txt")).write_text("\n".join(ids) + "\n")
    return torch.cat(features), torch.cat(labels), ids


def epoch(head, cache, criterion, batch, threshold, training=None, details=None):
    """Use upstream loss and image-averaged binary metrics, retaining the last batch."""
    x, y, ids = cache
    head.train(training is not None)
    order = torch.randperm(len(ids)) if training else torch.arange(len(ids))
    totals = Counter()
    for indices in order.split(batch):
        target = y[indices]
        with torch.set_grad_enabled(training is not None):
            pred = head([x[indices]])
            loss, _ = criterion(pred, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite segmentation loss")
            if training:
                opt, lr, wd = training
                lr.step()
                wd.step()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        logits = pred["logits"].detach()
        metrics = compute_binary_segmentation_metrics(logits, target, threshold=threshold)
        metrics["loss"] = loss.detach()
        for k, v in metrics.items():
            if k not in ("dice", "mae", "loss"):
                continue
            totals[k] += v.item() * len(indices)
        if details is not None:
            for j, idx in enumerate(indices.tolist()):
                sample = target[j:j+1]
                scores = compute_binary_segmentation_metrics(
                    logits[j:j+1], sample, threshold=threshold)
                details.append(dict(frame=ids[idx], positive=int(sample.any()),
                                    **{k: scores[k].item() for k in ("dice", "mae")}))
    return {k: v / len(ids) for k, v in totals.items()}


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    torch.manual_seed(cfg["seed"])
    print(torch.__version__, torch.cuda.get_device_name(), os.environ["CUDA_VISIBLE_DEVICES"])
    encoder = load_encoder(cfg)
    params = cfg["head"].copy()
    if params.pop("type") != "maskformer":
        raise ValueError("Expected MaskFormer")
    head = MaskFormerSegmentationHead(embed_dim=encoder.embed_dim, **params).cuda()
    criterion = BinarySegmentationLoss(**cfg["loss"]).cuda()
    train = encode(cfg, encoder, "Train", out)
    valid = encode(cfg, encoder, "Valid", out)
    hp = cfg["optimization"]
    batch, epochs = hp["batch_size"], hp["num_epochs"]
    steps = math.ceil(len(train[2]) / batch)
    opt = torch.optim.AdamW(head.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    lr = WarmupCosineLRSchedule(opt, steps, epochs, hp["lr"], hp["lr"], hp["final_lr"], hp["warmup"])
    wd = CosineWDSchedule(opt, steps, epochs, hp["weight_decay"], hp["final_weight_decay"])
    args = (criterion, batch, cfg["threshold"])
    logs, ckpt, results = out / "train_logs", out / "checkpoints", out / "results"
    history, best = [], -1
    for n in range(1, epochs + 1):
        tr = epoch(head, train, *args, training=(opt, lr, wd))
        val = epoch(head, valid, *args)
        row = dict(epoch=n, lr=opt.param_groups[0]["lr"], train_loss=tr["loss"],
                   train_mae=tr["mae"], train_dice=tr["dice"],
                   **{"val_" + k: v for k, v in val.items()})
        history.append(row)
        print(json.dumps(row))
        save_csv(logs / "epochs.csv", history)
        state = dict(epoch=n, head=head.state_dict(), opt=opt.state_dict(), val=val)
        torch.save(state, ckpt / "latest.pt")
        if val["dice"] > best:
            best = val["dice"]
            torch.save(state, ckpt / "best.pt")
    # Only access test images after the validation winner has been locked.
    chosen = torch.load(ckpt / "best.pt", map_location="cuda", weights_only=True)
    head.load_state_dict(chosen["head"], strict=True)
    del train, valid
    test = encode(cfg, encoder, "Test", out)
    rows = []
    scores = epoch(head, test, *args, details=rows)
    save_csv(results / "test_frames.csv", rows)
    report = dict(best_epoch=chosen["epoch"], validation=chosen["val"], test=scores,
                  count=len(rows))
    # Sensitivity to the single known validation/test duplicate, without re-selection.
    groups = {"positive": [r for r in rows if r["positive"]]}
    excluded = cfg.get("exclude_test_frame")
    if excluded:
        groups["without_" + excluded] = [r for r in rows if r["frame"] != excluded]
    for group, subset in groups.items():
        if not subset:
            continue
        report[group] = dict(count=len(subset), **{
            k: sum(r[k] for r in subset) / len(subset) for k in ("dice", "mae")})
    empty = [r for r in rows if not r["positive"]]
    report["empty"] = dict(count=len(empty), false_positive_frames=sum(r["dice"] == 0 for r in empty))
    (results / "test.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    from downstream_segmentation.plot import plot
    plot(out)
    print("FINISHED")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

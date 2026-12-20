"""Frozen ViT-L instance comparison. The test split is evaluated once after selection."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from downstream_segmentation.datasets import build
from downstream_segmentation.datasets.peld.data import SPLITS, audit
from downstream_segmentation.instance_head import InstanceHead, objective
from downstream_segmentation.instance_metrics import Scores
from downstream_segmentation.train import (
    CosineWDSchedule,
    WarmupCosineLRSchedule,
    load_encoder,
    save_csv,
)


def collate(items):
    images, labels, masks, ids = zip(*items)
    return torch.stack(images), labels, masks, ids


@torch.no_grad()
def cache(cfg, enc, split, out):
    ds = build(cfg, split)
    if len(ds) != cfg["counts"][split]:
        raise ValueError(split)
    features, ys, ms, keys = [], [], [], []
    for x, y, m, ids in DataLoader(
        ds,
        batch_size=cfg["optimization"]["batch_size"],
        num_workers=cfg["workers"],
        collate_fn=collate,
    ):
        features.append(enc(x.cuda())[0])
        ys.extend(y)
        ms.extend(m)
        keys.extend(ids)
    (out / (split + ".txt")).write_text("\n".join(keys) + "\n")
    labels = torch.nn.utils.rnn.pad_sequence(ys, batch_first=True, padding_value=-1)
    masks = torch.nn.utils.rnn.pad_sequence(ms, batch_first=True)
    if labels.size(1) > cfg["head"]["num_queries"]:
        raise ValueError("Truncated targets")
    print("encoded", split, len(keys), sum(map(len, ys)), labels.size(1))
    return torch.cat(features), labels.cuda(), masks.cuda(), keys


def epoch(cfg, head, features, training=None, dest=None):
    x, y, m, ids = features
    head.train(training is not None)
    order = torch.randperm(len(ids)) if training else torch.arange(len(ids))
    stats = Scores(cfg, not training)
    total = 0.0
    saved = []
    for idx in order.split(cfg["optimization"]["batch_size"]):
        labels, gt = y[idx], m[idx]
        with torch.set_grad_enabled(training is not None):
            output = head([x[idx]])
            loss = objective(output, labels, gt, cfg["loss"])
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            if training:
                opt, lr, wd = training
                lr.step()
                wd.step()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    head.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
        total += loss.item() * len(idx)
        arrays = stats.add(output["logits"], labels, gt, [ids[i] for i in idx.tolist()])
        if dest:
            saved.append(arrays)
    macro, classes = stats.summary()
    macro["loss"] = total / len(ids)
    if dest:
        save_csv(dest / "test_frames.csv", stats.rows)
        np.savez_compressed(
            dest / "instances.npz",
            **{k: np.concatenate([a[k] for a in saved]) for k in saved[0]}
        )
    return macro, classes


def run(out):
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    audit(cfg)
    (out / "split.csv").write_bytes(SPLITS.read_bytes())
    enc = load_encoder(cfg)
    kw = cfg["head"].copy()
    assert kw.pop("type") == "instance_maskformer"
    torch.manual_seed(cfg["seed"])
    head = InstanceHead(4, embed_dim=enc.embed_dim, **kw).cuda()
    digest = hashlib.sha256()
    for param in head.parameters():
        digest.update(param.detach().cpu().numpy().tobytes())
    print("initial head", digest.hexdigest())
    train = cache(cfg, enc, "Train", out)
    val = cache(cfg, enc, "Valid", out)
    hp = cfg["optimization"]
    steps = math.ceil(len(train[3]) / hp["batch_size"])
    num = hp["num_epochs"]
    opt = torch.optim.AdamW(
        head.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"]
    )
    lr = WarmupCosineLRSchedule(
        opt, steps, num, hp["lr"], hp["lr"], hp["final_lr"], hp["warmup"]
    )
    wd = CosineWDSchedule(opt, steps, num, hp["weight_decay"], hp["final_weight_decay"])
    hist, per = [], []
    best = -1
    for e in range(1, num + 1):
        tr, _ = epoch(cfg, head, train, (opt, lr, wd))
        valid, categories = epoch(cfg, head, val)
        row = dict(epoch=e, lr=opt.param_groups[0]["lr"])
        for prefix, metrics in [("train", tr), ("val", valid)]:
            row.update({prefix + "_" + k: v for k, v in metrics.items()})
        hist.append(row)
        per.extend(dict(epoch=e, category=k, **v) for k, v in categories.items())
        print(json.dumps(row))
        save_csv(out / "train_logs/epochs.csv", hist)
        save_csv(out / "train_logs/val_classes.csv", per)
        state = dict(
            epoch=e,
            head=head.state_dict(),
            opt=opt.state_dict(),
            val=valid,
            classes=categories,
        )
        torch.save(state, out / "checkpoints/latest.pt")
        if valid["map"] > best:
            torch.save(state, out / "checkpoints/best.pt")
            best = valid["map"]
    chosen = torch.load(
        out / "checkpoints/best.pt", map_location="cuda", weights_only=True
    )
    head.load_state_dict(chosen["head"], strict=True)
    del train, val
    test = cache(cfg, enc, "Test", out)
    results = out / "results"
    scores, categories = epoch(cfg, head, test, dest=results)
    report = dict(
        best_epoch=chosen["epoch"],
        validation=chosen["val"],
        test=scores,
        classes=categories,
        init_hash=digest.hexdigest(),
        count=len(test[3]),
    )
    (results / "test.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    from downstream_segmentation.plot import plot

    plot(out, ("loss", "dice", "mae", "map"))
    print("FINISHED")


if __name__ == "__main__":
    run(Path(sys.argv[1]))

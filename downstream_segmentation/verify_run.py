"""Read-only integrity checks for an existing Funet experiment directory."""
import csv
import json
import math
import sys
from pathlib import Path

import torch
import yaml


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify(out):
    cfg = yaml.safe_load((out / "config.yaml").read_text())
    counts, hp = cfg["counts"], cfg["optimization"]
    for split, count in counts.items():
        names = (out / (split + ".txt")).read_text().splitlines()
        assert len(names) == len(set(names)) == count, split
    rows = read_rows(out / "train_logs/epochs.csv")
    assert [int(r["epoch"]) for r in rows] == list(range(1, hp["num_epochs"] + 1))
    assert all(math.isfinite(float(v)) for r in rows for v in r.values())
    key = "iou" if "val_iou" in rows[0] else "dice"
    winner = max(rows, key=lambda r: float(r["val_" + key]))
    report = json.loads((out / "results/test.json").read_text())
    assert int(winner["epoch"]) == report["best_epoch"]
    for name, row in [("best", winner), ("latest", rows[-1])]:
        state = torch.load(out / f"checkpoints/{name}.pt", weights_only=True, map_location="cpu")
        assert state["epoch"] == int(row["epoch"])
        assert state["val"][key] == float(row["val_" + key])
        steps = math.ceil(counts["Train"] / hp["batch_size"]) * state["epoch"]
        assert {int(s["step"]) for s in state["opt"]["state"].values()} == {steps}
        print(name, "epoch", state["epoch"], "optimizer steps", steps)
    frames = read_rows(out / "results/test_frames.csv")
    assert [r["frame"] for r in frames] == (out / "Test.txt").read_text().splitlines()
    assert len(frames) == report["count"] == counts["Test"]
    for metric in report["test"].keys() - {"loss"}:
        mean = sum(float(r[metric]) for r in frames) / len(frames)
        assert math.isclose(mean, report["test"][metric], abs_tol=1e-6), metric
    print("Verified", len(rows), "epochs and", len(frames), "test predictions")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))

"""Preserve original instance boundaries, including overlapping same-class polygons."""

import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import normalize, to_tensor

SPLITS = Path(__file__).with_name("split.csv")


def audit(cfg):
    root = Path(cfg["data"])
    manifest = root / "manifest.csv"
    for path, key in [(manifest, "manifest_sha256"), (SPLITS, "split_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg[key]:
            raise ValueError(f"Unexpected {path}")
    with manifest.open() as stream:
        index = {r["id"]: r for r in csv.DictReader(stream)}
    with SPLITS.open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 610 or len(index) != 610 or {r["id"] for r in rows} != set(index):
        raise ValueError("Invalid PELD index")
    groups = {}
    for row in rows:
        item = index[row["id"]]
        if row["split"] == "excluded":
            continue
        for key in (row["group"], item["image_sha256"]):
            if not key or groups.setdefault(key, row["split"]) != row["split"]:
                raise ValueError("Split leakage")
        for kind in ["image", "label"]:
            if (
                hashlib.sha256((root / item[kind]).read_bytes()).hexdigest()
                != item[kind + "_sha256"]
            ):
                raise ValueError("Input drift: " + row["id"])
    return rows


def raster(lines, size):
    """One channel per line, no overwriting or union until semantic evaluation."""
    labels, masks = [], []
    for line in lines:
        if not line.strip():
            continue
        values = np.asarray(line.split(), dtype=np.float64)
        cls = int(values[0])
        xy = values[1:].reshape(-1, 2)
        if (
            cls not in range(4)
            or cls != values[0]
            or len(xy) < 3
            or not ((0 <= xy) & (xy <= 1)).all()
        ):
            raise ValueError("Invalid polygon")
        points = np.rint(xy * size).clip(0, size - 1).astype(np.int32)
        mask = cv2.fillPoly(np.zeros((size, size), np.uint8), [points], 1)
        if not mask.any():
            raise ValueError("Empty instance")
        masks.append(mask)
        labels.append(cls)
    return torch.tensor(labels, dtype=torch.long), torch.from_numpy(
        np.asarray(masks, dtype=np.uint8).reshape(-1, size, size)
    )


class Peld(Dataset):
    def __init__(self, root, split, size):
        self.root = Path(root)
        self.size = size
        key = {"Train": "train", "Valid": "val", "Test": "test"}[split]
        with SPLITS.open() as stream:
            self.ids = [r["id"] for r in csv.DictReader(stream) if r["split"] == key]
        self.frames = [self.root / "images" / f"{i}.jpg" for i in self.ids]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        with Image.open(self.frames[i]) as im:
            if im.size != (1280, 720):
                raise ValueError("Unexpected PELD size")
            rgb = im.convert("RGB").resize(
                (self.size, self.size), Image.Resampling.BILINEAR
            )
            x = normalize(to_tensor(rgb), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        labels, masks = raster(
            (self.root / "labels" / f"{self.ids[i]}.txt").read_text().splitlines(),
            self.size,
        )
        return x, labels, masks, self.ids[i]

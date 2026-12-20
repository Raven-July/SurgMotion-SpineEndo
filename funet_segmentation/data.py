"""Read the original INERVE splits. No dependency on private experiment folders."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from evals.segmentation_frozen.eval import SegmentationPairTransform


class Funet(Dataset):
    def __init__(self, root, split, size):
        folder = Path(root) / f"INERVE-{split}Set"
        self.frames = sorted((folder / "Frame").glob("*.png"))
        self.labels = folder / "GT"
        ids = {p.stem for p in self.frames}
        if ids != {p.stem for p in self.labels.glob("*.jpg")}:
            raise ValueError(f"Unpaired files in {folder}")
        self.transform = SegmentationPairTransform(size)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        path = self.frames[index]
        with Image.open(path) as rgb, Image.open(self.labels / (path.stem + ".jpg")) as gt:
            if rgb.size != gt.size:
                raise ValueError(f"Shape mismatch: {path}")
            # JPEG ringing creates nonzero background. Binarize before nearest resize.
            mask = torch.from_numpy(np.asarray(gt.convert("L")) >= 128).float()[None]
            image, mask = self.transform(rgb.convert("RGB"), mask)
        return image, mask, path.stem

"""Run with PYTHONPATH=. python funet_segmentation/test_funet.py."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from downstream_segmentation.datasets.funet.data import Funet
from downstream_segmentation.train import BinarySegmentationLoss, epoch


class PipelineTests(unittest.TestCase):
    def test_jpeg_threshold_and_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "INERVE-TrainSet"
            (folder / "Frame").mkdir(parents=True)
            (folder / "GT").mkdir()
            Image.new("RGB", (16, 16)).save(folder / "Frame/1.png")
            with self.assertRaises(ValueError):
                Funet(tmp, "Train", 16)
            label = np.full((16, 16), 4, dtype=np.uint8)
            label[8:] = 250
            Image.fromarray(label).save(folder / "GT/1.jpg", quality=100)
            _, mask, name = Funet(tmp, "Train", 16)[0]
            self.assertEqual(name, "1")
            self.assertEqual(mask.sum().item(), 128)

    def test_empty_masks_and_partial_last_batch(self):
        class Head(torch.nn.Module):
            def forward(self, features):
                return {"logits": features[0]}

        masks = torch.zeros(3, 1, 32, 32)
        masks[2] = 1
        predictions = torch.full_like(masks, -10.)
        records = []
        metrics = epoch(Head(), (predictions, masks, ["a", "b", "c"]),
                        BinarySegmentationLoss(), 2, .5, details=records)
        self.assertAlmostEqual(metrics["dice"], 2 / 3)
        self.assertEqual(set(metrics), {"dice", "mae", "loss"})
        self.assertEqual([r["positive"] for r in records], [0, 0, 1])


if __name__ == "__main__":
    unittest.main()

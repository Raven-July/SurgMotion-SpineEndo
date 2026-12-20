import unittest

import numpy as np
import torch

from downstream_segmentation.datasets.peld.data import raster
from downstream_segmentation.instance_head import InstanceHead, objective
from downstream_segmentation.instance_metrics import Scores, ap


class TestInstances(unittest.TestCase):
    def test_overlap(self):
        ids, y = raster(["0 0 0 1 0 1 1", "0 0 0 1 0 0 1", "2 0 0 1 0 1 1"], 16)
        self.assertEqual(ids.tolist(), [0, 0, 2])
        self.assertEqual(y.shape[0], 3)
        self.assertTrue((y.sum(0) > 1).any())

    def test_ap(self):
        self.assertEqual(
            ap([(1.0, "a", np.array([1.0])), (0.9, "a", np.array([1.0]))], 1),
            [1.0] * 10,
        )
        self.assertEqual(
            ap([(1.0, "a", np.array([0.0])), (0.9, "a", np.array([1.0]))], 1),
            [0.5] * 10,
        )
        self.assertLess(
            ap([(1.0, "a", np.array([1.0, 0.0])), (0.9, "a", np.array([1.0, 0.0]))], 2)[
                0
            ],
            0.51,
        )

    def test_union(self):
        k = torch.tensor([[0, 0, 1, 2, 3]])
        y = torch.eye(5).reshape(1, 5, 1, 5)
        s = Scores(dict(classes=list("abcd"), threshold=0.5), True)
        arr = s.add(
            (torch.nn.functional.one_hot(k, 5).float() * 20, y * 20 - 10), k, y, ["a"]
        )
        self.assertEqual(s.summary()[0]["dice"], 1.0)
        self.assertEqual(arr["semantic"][0, 0].sum(), 2)

    def test_backward(self):
        model = InstanceHead(
            4,
            embed_dim=64,
            target_size=32,
            patch_size=16,
            hidden_dim=64,
            decoder_channels=[64, 32],
            mask_dim=64,
            num_queries=10,
            num_decoder_layers=2,
            return_aux=True,
            num_feature_levels=1,
        )
        out = model([torch.randn(2, 4, 64)])
        self.assertEqual(out["logits"][1].shape, (2, 10, 32, 32))
        loss = objective(
            out,
            torch.tensor([[0, 0], [1, -1]]),
            torch.ones(2, 2, 32, 32),
            dict(
                class_weight=2,
                bce_weight=5,
                dice_weight=5,
                no_object_weight=0.15,
                aux_weight=0.25,
            ),
        )
        loss.backward()
        self.assertTrue(model.classifier.weight.grad.norm() > 0)
        self.assertTrue(model.query_embed.weight.grad.norm() > 0)


if __name__ == "__main__":
    unittest.main()

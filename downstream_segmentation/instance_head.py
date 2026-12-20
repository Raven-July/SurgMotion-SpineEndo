"""MaskFormer with a label and a separate mask for every learned query."""

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from src.models.segmentation import MaskFormerSegmentationHead


class InstanceHead(MaskFormerSegmentationHead):
    def __init__(self, classes, **kw):
        super().__init__(**kw)
        self.classifier = torch.nn.Linear(self.hidden_dim, classes + 1)

    def _predict_masks(self, q, mask_features):
        # The upstream binary head slices query zero. Keep all queries including auxiliaries.
        return self.classifier(q), torch.einsum(
            "bqc,bchw->bqhw", self.mask_embed(q), mask_features
        )


@torch.no_grad()
def match(logits, masks, labels, gt, c):
    """Batched pair costs, then independent one-to-one assignment per image."""
    if gt.size(1) > masks.size(1):
        raise ValueError("Not enough queries")
    x = masks.flatten(2)
    y = gt.float().flatten(2).transpose(1, 2)
    p = x.sigmoid()
    dice = 1 - (2 * (p @ y) + 1) / (p.sum(-1, keepdim=True) + y.sum(1).unsqueeze(1) + 1)
    bce = F.softplus(x).mean(-1, keepdim=True) - (x @ y) / x.size(-1)
    cls = logits.softmax(-1).gather(
        2, labels.clamp_min(0)[:, None, :].expand(-1, x.size(1), -1)
    )
    cost = (
        (c["dice_weight"] * dice + c["bce_weight"] * bce - c["class_weight"] * cls)
        .cpu()
        .numpy()
    )
    n = (labels >= 0).sum(1).tolist()
    pairs = []
    for i, k in enumerate(n):
        q, t = linear_sum_assignment(cost[i, :, :k])
        pairs.extend((i, int(a), int(b)) for a, b in zip(q, t))
    return torch.tensor(pairs, device=gt.device, dtype=torch.long).reshape(-1, 3).T


def objective(outputs, labels, gt, c):
    def layer(pair):
        logits, masks = pair
        i, q, t = match(logits, masks, labels, gt, c)
        bg = logits.size(-1) - 1
        target = labels.new_full(logits.shape[:2], bg)
        target[i, q] = labels[i, t]
        weights = logits.new_ones(bg + 1)
        weights[bg] = c["no_object_weight"]
        loss = c["class_weight"] * F.cross_entropy(
            logits.transpose(1, 2), target, weight=weights
        )
        if len(i):
            x = masks[i, q].flatten(1)
            y = gt[i, t].float().flatten(1)
            p = x.sigmoid()
            dice = 1 - (2 * (p * y).sum(1) + 1) / (p.sum(1) + y.sum(1) + 1)
            loss = (
                loss
                + c["bce_weight"] * F.binary_cross_entropy_with_logits(x, y)
                + c["dice_weight"] * dice.mean()
            )
        return loss

    return layer(outputs["logits"]) + c["aux_weight"] * sum(
        layer(pair) for pair in outputs["aux_logits"]
    )

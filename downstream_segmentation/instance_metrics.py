"""Per-class mask AP (101-point interpolation) and semantic IoU/Dice on the evaluation grid."""

import numpy as np
import torch


def ap(records, n_gt):
    # records contain (score, image id, class-specific IoUs) for one class.
    if n_gt == 0:
        raise ValueError("No ground truth for this class")
    if not records:
        return [0.0] * 10
    ranked = sorted(records, key=lambda r: -r[0])
    result = []
    for level in range(50, 96, 5):
        used = set()
        hits = []
        for _, image, ious in ranked:
            match = next(
                (
                    int(j)
                    for j in np.argsort(-ious)
                    if ious[j] >= level / 100 and (image, j) not in used
                ),
                None,
            )
            hits.append(match is not None)
            if match is not None:
                used.add((image, match))
        tp = np.cumsum(hits)
        precision = tp / np.arange(1, len(hits) + 1)
        envelope = np.r_[np.maximum.accumulate(precision[::-1])[::-1], 0.0]
        result.append(
            float(envelope[np.searchsorted(tp / n_gt, np.arange(101) / 100)].mean())
        )
    return result


class Scores:
    def __init__(self, cfg, instances):
        self.names = cfg["classes"]
        self.threshold = cfg["threshold"]
        self.instances = instances
        self.counts = np.zeros((4, 5), dtype=np.float64)
        self.records = [[] for _ in self.names]
        self.rows = []

    @torch.no_grad()
    def add(self, pair, labels, gt, ids):
        cls, logits = pair
        prob = cls.softmax(-1)
        score, category = prob[:, :, :4].max(2)
        bits = logits.sigmoid() > self.threshold
        assigned = prob.argmax(-1)
        p = bits.flatten(2).float()
        g = gt.flatten(2).float()
        inter = p @ g.transpose(1, 2)
        ious = (
            (inter / (p.sum(2)[:, :, None] + g.sum(2)[:, None, :] - inter).clamp_min(1))
            .cpu()
            .numpy()
        )
        # AP scores combine class probability and mean mask confidence inside the predicted region.
        score = (
            score
            * (logits.sigmoid() * bits).sum((2, 3))
            / bits.sum((2, 3)).clamp_min(1)
        )
        semantic = []
        for k, name in enumerate(self.names):
            y = (g * (labels == k).unsqueeze(-1)).amax(1)
            flag = (assigned == k).unsqueeze(-1)
            x = (p * flag).amax(1)
            soft = (logits.flatten(2).sigmoid() * flag).amax(1)
            counts = torch.stack(
                [
                    (labels == k).sum(1),
                    (x * y).sum(1),
                    x.sum(1),
                    y.sum(1),
                    (soft - y).abs().mean(1),
                ],
                1,
            )
            arr = counts.cpu().numpy()
            self.counts[k] += arr.sum(0)
            for key, (n, tp, pred, actual, mae) in zip(ids, arr):
                self.rows.append(
                    dict(
                        frame=key,
                        category=k,
                        instances=int(n),
                        intersection=int(tp),
                        pred_pixels=int(pred),
                        gt_pixels=int(actual),
                        dice=float(2 * tp / (pred + actual)) if pred + actual else 1.0,
                        mae=float(mae),
                    )
                )
            semantic.append(x.bool().reshape_as(bits[:, 0]))
        if self.instances:
            for i, key in enumerate(ids):
                target = labels[i].cpu().numpy()
                for j, (s, k) in enumerate(
                    zip(score[i].tolist(), category[i].tolist())
                ):
                    if s > 0:
                        self.records[k].append((s, key, ious[i, j, target == k]))
        if not self.instances:
            return None
        return dict(
            ids=np.asarray(ids),
            prob=prob.cpu().numpy(),
            scores=score.cpu().numpy(),
            masks=bits.cpu().numpy(),
            labels=labels.cpu().numpy(),
            gt=gt.cpu().numpy(),
            semantic=torch.stack(semantic, 1).cpu().numpy(),
        )

    def summary(self):
        classes = {}
        for k, name in enumerate(self.names):
            n, tp, p, g, mae = self.counts[k]
            row = dict(
                instances=int(n),
                dice=float(2 * tp / max(p + g, 1)),
                iou=float(tp / max(p + g - tp, 1)),
                mae=float(mae * 4 / len(self.rows)),
            )
            if self.instances:
                values = ap(self.records[k], n)
                row.update(ap50=values[0], ap75=values[5], map=float(np.mean(values)))
            classes[name] = row
        macro = {
            key: float(np.mean([r[key] for r in classes.values()]))
            for key in row
            if key != "instances"
        }
        return macro, classes

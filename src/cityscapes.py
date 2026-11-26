# -*- coding: utf-8 -*-
"""Cityscapes helpers: label id mapping, palette, metrics."""
import numpy as np

# 34 raw labelIds -> 19 trainIds (official mapping)
ID2TRAIN = {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9,
    23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18,
}
IGNORE = 255

CLASSES = [
    'road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
    'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car',
    'truck', 'bus', 'train', 'motorcycle', 'bicycle',
]

# official Cityscapes palette for the 19 train ids
PALETTE = np.array([
    [128, 64, 128], [244, 35, 232], [70, 70, 70], [102, 102, 156],
    [190, 153, 153], [153, 153, 153], [250, 170, 30], [220, 220, 0],
    [107, 142, 35], [152, 251, 152], [70, 130, 180], [220, 20, 60],
    [255, 0, 0], [0, 0, 142], [0, 0, 70], [0, 60, 100],
    [0, 80, 100], [0, 0, 230], [119, 11, 32],
], dtype=np.uint8)


def labelids_to_trainids(arr):
    """Raw Cityscapes labelIds (0-33) -> 19-class trainIds, others -> 255."""
    out = np.full(arr.shape[:2], IGNORE, dtype=np.uint8)
    for raw, tid in ID2TRAIN.items():
        out[arr == raw] = tid
    return out


def colorize(train_ids):
    """19-class map -> RGB image for visualization."""
    h, w = train_ids.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for tid in range(19):
        out[train_ids == tid] = PALETTE[tid]
    return out


class ConfusionMatrix:
    def __init__(self, n=19):
        self.n = n
        self.mat = np.zeros((n, n), dtype=np.int64)

    def update(self, pred, target):
        pred = pred.reshape(-1)
        target = target.reshape(-1)
        keep = target != IGNORE
        pred = pred[keep]
        target = target[keep]
        idx = target.astype(np.int64) * self.n + pred.astype(np.int64)
        self.mat += np.bincount(idx, minlength=self.n ** 2).reshape(self.n, self.n)

    def compute(self):
        mat = self.mat
        tp = np.diag(mat).astype(np.float64)
        fp = mat.sum(axis=0) - tp
        fn = mat.sum(axis=1) - tp
        iou = tp / np.maximum(tp + fp + fn, 1)
        present = (mat.sum(axis=1) > 0)
        miou = float(iou[present].mean()) if present.any() else 0.0
        per_class = {CLASSES[i]: (float(iou[i]) if present[i] else None) for i in range(self.n)}
        total = mat.sum()
        acc = float(tp.sum() / max(total, 1))
        macc = float((tp[present] / np.maximum(mat.sum(axis=1)[present], 1)).mean()) if present.any() else 0.0
        return {
            'miou': miou,
            'pixel_acc': acc,
            'mean_acc': macc,
            'iou': [float(x) if present[i] else None for i, x in enumerate(iou)],
            'per_class': per_class,
            'n_classes_present': int(present.sum()),
        }

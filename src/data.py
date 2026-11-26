# -*- coding: utf-8 -*-
"""Datasets and transforms for Cityscapes semantic segmentation."""
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_splits(root, split):
    path = os.path.join(root, 'splits.json')
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            names = json.load(f).get(split)
        if names:
            return names
    # fall back to whatever is on disk (e.g. after running prepare.py --only val)
    d = os.path.join(root, 'img', split)
    return sorted(n[:-4] for n in os.listdir(d) if n.endswith('.jpg'))


class CityscapesSeg(Dataset):
    """Reads data/img/<split>/<name>.jpg + data/mask/<split>/<name>.png."""

    def __init__(self, root, split, crop=512, train=True, scale=(0.75, 1.0), names=None):
        self.root = root
        self.split = split
        self.crop = crop
        self.train = train
        self.scale = scale
        self.names = names if names is not None else load_splits(root, split)

    def __len__(self):
        return len(self.names)

    def _load(self, name):
        img = Image.open(os.path.join(self.root, 'img', self.split, name + '.jpg')).convert('RGB')
        mask = Image.open(os.path.join(self.root, 'mask', self.split, name + '.png'))
        return img, mask

    def __getitem__(self, i):
        name = self.names[i]
        img, mask = self._load(name)
        img = np.array(img, dtype=np.uint8)
        mask = np.array(mask, dtype=np.uint8)
        if self.train:
            img, mask = self._train_aug(img, mask)
        else:
            img = img.astype(np.float32) / 255.0
        x = (img - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()
        y = torch.from_numpy(np.ascontiguousarray(mask)).long()
        return {'pixel_values': x, 'labels': y, 'name': name}

    def _train_aug(self, img, mask):
        h, w = mask.shape
        s = random.uniform(*self.scale)
        cs = min(int(round(self.crop * s)), h, w)
        top = random.randint(0, h - cs)
        left = random.randint(0, w - cs)
        img = img[top:top + cs, left:left + cs]
        mask = mask[top:top + cs, left:left + cs]

        if random.random() < 0.5:
            img = img[:, ::-1]
            mask = mask[:, ::-1]

        img = Image.fromarray(np.ascontiguousarray(img)).resize((self.crop, self.crop), Image.BILINEAR)
        mask = Image.fromarray(np.ascontiguousarray(mask)).resize((self.crop, self.crop), Image.NEAREST)

        arr = np.array(img, dtype=np.float32) / 255.0
        arr = self._photometric(arr)
        return arr, np.array(mask, dtype=np.uint8)

    @staticmethod
    def _photometric(arr):
        b = random.uniform(0.8, 1.2)
        c = random.uniform(0.8, 1.2)
        s = random.uniform(0.8, 1.2)
        arr = np.clip(arr * b, 0, 1)
        gray = arr.mean(axis=2, keepdims=True)
        arr = np.clip((arr - gray) * c + gray, 0, 1)
        arr = np.clip((arr - arr.mean()) * s + arr.mean(), 0, 1)
        return arr

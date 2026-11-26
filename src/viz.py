# -*- coding: utf-8 -*-
"""Qualitative grid: image | ground truth | prediction (+ optional error map).

Example:
    python src/viz.py --ckpt runs/b0_512_ce/best.pt --tta flip --n 6 \
        --out results/figs/qual_b0.png
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw

from cityscapes import colorize, PALETTE
from data import CityscapesSeg
from evaluate import build, forward_probs


def to_img(t):
    x = t.numpy().transpose(1, 2, 0)
    x = x * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    return np.clip(x * 255, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'E:\street_seg\data')
    ap.add_argument('--ckpt', default=r'E:\street_seg\runs\b0_512_ce\best.pt')
    ap.add_argument('--model-id', default='')
    ap.add_argument('--split', default='val')
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--tta', default='flip', choices=['none', 'flip', 'ms', 'full'])
    ap.add_argument('--out', default=r'E:\street_seg\results\figs\qual.png')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, _ = build(args.ckpt, device, args.model_id)
    if args.tta == 'none':
        scales, flips = [1.0], [False]
    elif args.tta == 'flip':
        scales, flips = [1.0], [False, True]
    elif args.tta == 'ms':
        scales, flips = [0.75, 1.0, 1.25], [False]
    else:
        scales, flips = [0.75, 1.0, 1.25], [False, True]

    ds = CityscapesSeg(args.root, args.split, train=False)
    # spread the samples over the split so the grid is not all from one scene type
    step = max(1, len(ds) // args.n)
    idxs = [i * step for i in range(args.n)]

    rows = []
    for i in idxs:
        b = ds[i]
        x = b['pixel_values'].unsqueeze(0).to(device)
        y = b['labels'].numpy().astype(np.uint8)
        pred = forward_probs(model, x, device, scales, flips).argmax(1)[0].cpu().numpy().astype(np.uint8)
        rows.append((to_img(b['pixel_values']), y, pred))

    h, w = rows[0][0].shape[:2]
    pad, head = 6, 18
    canvas = Image.new('RGB', (w * 3 + pad * 2, (h + head) * len(rows) + pad), 'white')
    draw = ImageDraw.Draw(canvas)
    for r, (img, y, pred) in enumerate(rows):
        top = r * (h + head) + head
        canvas.paste(Image.fromarray(img), (0, top))
        canvas.paste(Image.fromarray(colorize(y)), (w + pad, top))
        err = colorize(pred)
        canvas.paste(Image.fromarray(err), (2 * (w + pad), top))
        draw.text((4, top - head + 3), 'input', fill='black')
        draw.text((w + pad + 4, top - head + 3), 'ground truth', fill='black')
        draw.text((2 * (w + pad) + 4, top - head + 3), 'prediction (%s)' % args.tta, fill='black')
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    canvas.save(args.out)
    print('saved', args.out, canvas.size)


if __name__ == '__main__':
    main()

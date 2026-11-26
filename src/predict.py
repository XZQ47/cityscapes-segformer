# -*- coding: utf-8 -*-
"""Inference / latency benchmark for a segmentation checkpoint."""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from cityscapes import colorize
from data import MEAN, STD


def build(ckpt_path, device, model_id=''):
    from transformers import SegformerForSemanticSegmentation
    if model_id:
        model = SegformerForSemanticSegmentation.from_pretrained(
            model_id, num_labels=19, ignore_mismatched_sizes=True)
        return model.to(device).eval(), {'model_name': model_id}
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = SegformerForSemanticSegmentation.from_pretrained(
        ckpt['model_name'], num_labels=19, ignore_mismatched_sizes=True)
    model.load_state_dict(ckpt['model_state'])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict(model, img_path, device, size=(1024, 512), fp16=True):
    img = Image.open(img_path).convert('RGB').resize(size, Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    x = torch.from_numpy(((arr - MEAN) / STD).transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    with torch.autocast('cuda', dtype=torch.float16, enabled=fp16 and device.type == 'cuda'):
        logits = model(pixel_values=x).logits
    logits = nn.functional.interpolate(logits.float(), size=(size[1], size[0]), mode='bilinear',
                                       align_corners=False)
    return logits.argmax(1)[0].cpu().numpy().astype(np.uint8), np.array(img)


def bench(model, device, size=(1024, 512), fp16=True, iters=50, warmup=10):
    x = torch.randn(1, 3, size[1], size[0], device=device)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    for _ in range(warmup):
        with torch.autocast('cuda', dtype=torch.float16, enabled=fp16 and device.type == 'cuda'):
            model(pixel_values=x)
    torch.cuda.synchronize() if device.type == 'cuda' else None
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.float16, enabled=fp16 and device.type == 'cuda'):
            model(pixel_values=x)
        torch.cuda.synchronize() if device.type == 'cuda' else None
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {'p50_ms': float(np.percentile(ts, 50)), 'p95_ms': float(np.percentile(ts, 95)),
            'fps': float(1000.0 / np.percentile(ts, 50)), 'fp16': fp16,
            'size': [size[1], size[0]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=r'E:\street_seg\runs\b0_512_ce\best.pt')
    ap.add_argument('--model-id', default='', help='bench an official HF checkpoint instead of a local ckpt')
    ap.add_argument('--image', default='')
    ap.add_argument('--out-dir', default=r'E:\street_seg\runs\b0_512_ce\viz')
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--tag', default='', help='name used in results/latency_<tag>.json')
    ap.add_argument('--iters', type=int, default=50)
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, _ = build(args.ckpt, device, args.model_id)

    if args.bench:
        rows = []
        for fp16 in (False, True):
            r = bench(model, device, fp16=fp16, iters=args.iters)
            rows.append(r)
            print(json.dumps(r, ensure_ascii=False))
        out = os.path.join(os.path.dirname(args.ckpt) if not args.model_id else r'E:\street_seg\results',
                           'latency.json')
        if args.tag:
            os.makedirs(r'E:\street_seg\results', exist_ok=True)
            out = os.path.join(r'E:\street_seg\results', 'latency_%s.json' % args.tag)
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(rows, f, indent=1)
        print('saved', out)

    if args.image:
        os.makedirs(args.out_dir, exist_ok=True)
        pred, rgb = predict(model, args.image, device)
        color = colorize(pred)
        h, w = pred.shape
        canvas = np.zeros((h * 2 + 8, w, 3), dtype=np.uint8)
        canvas[:h] = rgb
        canvas[h + 8:] = color
        out = os.path.join(args.out_dir, 'pred_' + os.path.basename(args.image).rsplit('.', 1)[0] + '.png')
        Image.fromarray(canvas).save(out)
        print('saved', out)


if __name__ == '__main__':
    main()

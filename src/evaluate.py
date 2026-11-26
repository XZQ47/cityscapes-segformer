# -*- coding: utf-8 -*-
"""Evaluate a checkpoint on the val split, optionally with flip / multi-scale TTA."""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cityscapes import ConfusionMatrix
from data import CityscapesSeg

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build(ckpt_path, device, model_id=''):
    from transformers import SegformerForSemanticSegmentation
    if model_id:
        model = SegformerForSemanticSegmentation.from_pretrained(model_id, num_labels=19,
                                                                 ignore_mismatched_sizes=True)
        return model.to(device).eval(), {'model_name': model_id, 'miou': None}
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = SegformerForSemanticSegmentation.from_pretrained(
        ckpt['model_name'], num_labels=19, ignore_mismatched_sizes=True)
    model.load_state_dict(ckpt['model_state'])
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def forward_probs(model, x, device, scales, flips):
    """Average softmax over (scale, flip) combinations; logits upsampled to x's size."""
    h, w = x.shape[-2:]
    acc = None
    n = 0
    for s in scales:
        if s != 1.0:
            xs = nn.functional.interpolate(x, scale_factor=s, mode='bilinear', align_corners=False)
        else:
            xs = x
        for f in flips:
            inp = torch.flip(xs, dims=[3]) if f else xs
            with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                logits = model(pixel_values=inp).logits
            logits = nn.functional.interpolate(logits.float(), size=(h, w), mode='bilinear',
                                               align_corners=False)
            if f:
                logits = torch.flip(logits, dims=[3])
            p = torch.softmax(logits, dim=1)
            acc = p if acc is None else acc + p
            n += 1
    return acc / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'E:\street_seg\data')
    ap.add_argument('--ckpt', default=r'E:\street_seg\runs\b0_512\best.pt')
    ap.add_argument('--model-id', default='', help='evaluate an official HF checkpoint directly')
    ap.add_argument('--tag', default='', help='suffix for the output json')
    ap.add_argument('--split', default='val')
    ap.add_argument('--batch-size', type=int, default=2)
    ap.add_argument('--tta', default='none', choices=['none', 'flip', 'ms', 'full'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, ckpt = build(args.ckpt, device, args.model_id)

    if args.tta == 'none':
        scales, flips = [1.0], [False]
    elif args.tta == 'flip':
        scales, flips = [1.0], [False, True]
    elif args.tta == 'ms':
        scales, flips = [0.75, 1.0, 1.25], [False]
    else:
        scales, flips = [0.75, 1.0, 1.25], [False, True]

    ds = CityscapesSeg(args.root, args.split, train=False)
    names = ds.names[:args.limit] if args.limit else ds.names
    ds = CityscapesSeg(args.root, args.split, train=False, names=names)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    cm = ConfusionMatrix(19)
    for i, batch in enumerate(loader):
        x = batch['pixel_values'].to(device, non_blocking=True)
        y = batch['labels'].numpy().astype(np.uint8)
        probs = forward_probs(model, x, device, scales, flips)
        pred = probs.argmax(1).cpu().numpy().astype(np.uint8)
        cm.update(pred, y)
        if (i + 1) % 25 == 0:
            print('batch %d/%d' % (i + 1, len(loader)), flush=True)

    res = cm.compute()
    res['tta'] = args.tta
    res['ckpt'] = args.ckpt
    res['model_name'] = ckpt.get('model_name') or args.model_id
    res['init_model'] = ckpt.get('init_model', '')
    res['split'] = args.split
    res['n_images'] = len(names)
    res['scales'] = scales
    res['flips'] = flips
    res['train_val_miou'] = ckpt.get('miou')
    print(json.dumps({'miou': res['miou'], 'pixel_acc': res['pixel_acc'],
                      'mean_acc': res['mean_acc'], 'tta': args.tta,
                      'n_images': len(names)}, ensure_ascii=False))
    out = args.out or os.path.join(os.path.dirname(args.ckpt) or '.',
                                   'eval_%s_%s%s.json' % (args.split, args.tta,
                                                          ('_' + args.tag) if args.tag else ''))
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print('saved', out)


if __name__ == '__main__':
    main()

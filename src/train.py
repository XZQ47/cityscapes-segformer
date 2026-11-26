# -*- coding: utf-8 -*-
"""Fine-tune a HuggingFace SegFormer on Cityscapes (19 classes)."""
import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cityscapes import ConfusionMatrix
from data import CityscapesSeg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device, ignore=255):
    model.eval()
    cm = ConfusionMatrix(19)
    for batch in loader:
        x = batch['pixel_values'].to(device, non_blocking=True)
        y = batch['labels'].numpy()
        with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
            out = model(pixel_values=x).logits
        out = nn.functional.interpolate(out, size=y.shape[-2:], mode='bilinear', align_corners=False)
        pred = out.argmax(1).float().cpu().numpy().astype(np.uint8)
        cm.update(pred, y.astype(np.uint8))
    return cm.compute()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'E:\street_seg\data')
    ap.add_argument('--model', default='nvidia/mit-b0')
    ap.add_argument('--init-model', default='',
                    help='start from an already fine-tuned segmentation checkpoint '
                         '(e.g. nvidia/segformer-b0-finetuned-cityscapes-1024-1024)')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--lr', type=float, default=6e-5)
    ap.add_argument('--head-lr-mult', type=float, default=10.0)
    ap.add_argument('--weight-decay', type=float, default=0.01)
    ap.add_argument('--crop', type=int, default=512)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--warmup-iters', type=int, default=500)
    ap.add_argument('--val-subset', type=int, default=300)
    ap.add_argument('--out', default=r'E:\street_seg\runs\b0_512')
    ap.add_argument('--loss', default='ce', choices=['ce', 'wbce'],
                    help='wbce: inverse-sqrt-frequency class weights (rare-class boost)')
    ap.add_argument('--weight-samples', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resume', default='')
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    from transformers import SegformerForSemanticSegmentation
    src = args.init_model or args.model
    model = SegformerForSemanticSegmentation.from_pretrained(
        src, num_labels=19, ignore_mismatched_sizes=True,
        id2label={i: c for i, c in enumerate(
            ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
             'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car',
             'truck', 'bus', 'train', 'motorcycle', 'bicycle'])},
        label2id={c: i for i, c in enumerate(
            ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light',
             'traffic sign', 'vegetation', 'terrain', 'sky', 'person', 'rider', 'car',
             'truck', 'bus', 'train', 'motorcycle', 'bicycle'])},
    ).to(device)

    train_ds = CityscapesSeg(args.root, 'train', crop=args.crop, train=True)
    val_names = CityscapesSeg(args.root, 'val', train=False).names
    rng = random.Random(0)
    subset = rng.sample(val_names, min(args.val_subset, len(val_names)))
    val_ds = CityscapesSeg(args.root, 'val', crop=args.crop, train=False, names=subset)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=2, pin_memory=True)

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim == 1 else decay).append(p)
    groups = [
        {'params': decay, 'weight_decay': args.weight_decay},
        {'params': no_decay, 'weight_decay': 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')
    if args.loss == 'wbce':
        cnt = np.zeros(19, dtype=np.float64)
        rng2 = random.Random(1)
        for nm in rng2.sample(train_ds.names, min(args.weight_samples, len(train_ds.names))):
            m = np.array(__import__('PIL.Image', fromlist=['Image']).Image.open(
                os.path.join(args.root, 'mask', 'train', nm + '.png')))
            cnt += np.bincount(m[m != 255].reshape(-1), minlength=19)[:19]
        freq = np.maximum(cnt, 1) / max(cnt.sum(), 1)
        w = (1.0 / np.sqrt(freq))
        w = w / w.mean()
        print('class weights:', np.round(w, 3).tolist(), flush=True)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device),
                                   ignore_index=255)
    else:
        crit = nn.CrossEntropyLoss(ignore_index=255)

    iters_per_epoch = len(train_loader)
    total_iters = iters_per_epoch * args.epochs
    base_lrs = [args.lr, args.lr * args.head_lr_mult]
    for g, b in zip(opt.param_groups, base_lrs):
        g['base_lr'] = b

    def poly(step):
        if step < args.warmup_iters:
            return (step + 1) / max(args.warmup_iters, 1)
        p = (step - args.warmup_iters) / max(total_iters - args.warmup_iters, 1)
        return max(0.0, (1 - p) ** 1.0)

    log_path = os.path.join(args.out, 'log.csv')
    with open(log_path, 'w', newline='', encoding='utf-8') as f:
        csv.writer(f).writerow(['epoch', 'iter', 'lr', 'train_loss', 'val_miou', 'val_acc', 'sec'])

    best = -1.0
    best_epoch = -1
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        run_loss = 0.0
        n_seen = 0
        for i, batch in enumerate(train_loader):
            fac = poly(step)
            for g in opt.param_groups:
                g['lr'] = g['base_lr'] * fac
            x = batch['pixel_values'].to(device, non_blocking=True)
            y = batch['labels'].to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=device.type == 'cuda'):
                out = model(pixel_values=x).logits
                up = nn.functional.interpolate(out, size=y.shape[-2:], mode='bilinear', align_corners=False)
                loss = crit(up, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run_loss += float(loss) * x.size(0)
            n_seen += x.size(0)
            step += 1
            if (i + 1) % 50 == 0:
                print('ep %02d it %03d/%03d loss %.4f lr %.2e' % (
                    epoch + 1, i + 1, iters_per_epoch, run_loss / max(n_seen, 1),
                    opt.param_groups[0]['lr']), flush=True)

        if len(val_ds) > 0:
            res = evaluate(model, val_loader, device)
        else:
            res = {'miou': 0.0, 'pixel_acc': 0.0, 'per_class': {}}
        loss_ep = run_loss / max(n_seen, 1)
        sec = time.time() - t0
        print('== epoch %d  train_loss %.4f  val mIoU %.4f  aAcc %.4f  (%.0fs)' % (
            epoch + 1, loss_ep, res['miou'], res['pixel_acc'], sec), flush=True)
        with open(log_path, 'a', newline='', encoding='utf-8') as f:
            csv.writer(f).writerow([epoch + 1, step, opt.param_groups[0]['lr'],
                                    round(loss_ep, 5), round(res['miou'], 5),
                                    round(res['pixel_acc'], 5), int(sec)])

        ckpt = {
            'model_state': model.state_dict(),
            'epoch': epoch + 1,
            'miou': res['miou'],
            'args': vars(args),
            'model_name': args.model,
            'init_model': args.init_model,
        }
        torch.save(ckpt, os.path.join(args.out, 'last.pt'))
        if res['miou'] > best:
            best = res['miou']
            best_epoch = epoch + 1
            torch.save(ckpt, os.path.join(args.out, 'best.pt'))
            with open(os.path.join(args.out, 'best.json'), 'w', encoding='utf-8') as f:
                json.dump({'epoch': best_epoch, 'val_miou': best,
                           'val_pixel_acc': res['pixel_acc'],
                           'per_class': res['per_class']}, f, indent=1, ensure_ascii=False)
        print('   best so far %.4f @ epoch %d' % (best, best_epoch), flush=True)

    print('DONE best %.4f @ epoch %d, total %.0f min' % (best, best_epoch, (time.time() - t0) / 60))


if __name__ == '__main__':
    main()

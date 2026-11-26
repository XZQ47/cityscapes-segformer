# -*- coding: utf-8 -*-
"""Collect every eval_*.json / latency.json under results/ into a markdown table.

    python src/collect.py            # prints markdown
    python src/collect.py --write     # also writes results/summary.md
"""
import argparse
import glob
import json
import os

ROOT = r'E:\street_seg\results'


def load_all():
    evals = []
    for p in sorted(glob.glob(os.path.join(ROOT, 'eval_*.json'))):
        with open(p, encoding='utf-8') as f:
            r = json.load(f)
        r['__file'] = os.path.basename(p)
        evals.append(r)
    lats = []
    for p in sorted(glob.glob(os.path.join(ROOT, 'latency_*.json'))):
        with open(p, encoding='utf-8') as f:
            for row in json.load(f):
                row['__file'] = os.path.basename(p)
                row['__model'] = row['__file'].replace('latency_', '').replace('.json', '')
                lats.append(row)
    return evals, lats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()

    evals, lats = load_all()
    evals.sort(key=lambda r: r.get('miou', 0))
    lines = ['## val split (official 500 images, 1024x512 protocol)', '',
             '| run | TTA | mIoU | pixel acc | mean acc |',
             '|---|---|---|---|---|']
    for r in evals:
        run = r['__file'][len('eval_'):-len('.json')]
        run = run.rsplit('_', 1)[0] if run.endswith(('_none', '_flip', '_ms', '_full')) else run
        run = run or 'official_b0'
        lines.append('| %s | %s | %.4f | %.4f | %.4f |' % (
            run, r.get('tta', '-'), r.get('miou', 0), r.get('pixel_acc', 0), r.get('mean_acc', 0)))
    lines += ['', '## latency (batch=1, 1024x512, RTX 3060 Laptop)', '',
              '| model | precision | p50 ms | p95 ms | img/s |', '|---|---|---|---|---|']
    for row in lats:
        lines.append('| %s | %s | %.1f | %.1f | %.1f |' % (
            row['__model'], 'fp16' if row.get('fp16') else 'fp32',
            row.get('p50_ms', 0), row.get('p95_ms', 0), row.get('fps', 0)))
    text = '\n'.join(lines)
    print(text)
    if args.write:
        with open(os.path.join(ROOT, 'summary.md'), 'w', encoding='utf-8') as f:
            f.write(text + '\n')
        print('\nwritten', os.path.join(ROOT, 'summary.md'))


if __name__ == '__main__':
    main()

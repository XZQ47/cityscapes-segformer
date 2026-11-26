# -*- coding: utf-8 -*-
"""Convert the parquet mirror of Cityscapes into a plain image/mask tree.

Output layout (half resolution, 1024x512):
    data/img/<split>/<idx>.jpg
    data/mask/<split>/<idx>.png      (trainIds, 255 = ignore)
    data/splits.json                 {"train": [...], "val": [...], "meta": {...}}

The mirror ships its own train/test shards; we use those as train/val and drop
any val image whose content hash also appears in train (duplicate guard).
"""
import argparse
import hashlib
import io
import json
import os

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from cityscapes import labelids_to_trainids

W, H = 1024, 512


def shard_urls():
    train = ['train-%05d-of-00014.parquet' % i for i in range(14)]
    val = ['validation-%05d-of-00003.parquet' % i for i in range(3)]
    test = ['test-%05d-of-00007.parquet' % i for i in range(7)]
    return train, val, test


def _disk(img_dir, split):
    """Names already present on disk (used when a split was skipped this run)."""
    d = os.path.join(img_dir, split)
    if not os.path.isdir(d):
        return []
    return sorted(n[:-4] for n in os.listdir(d) if n.endswith('.jpg'))


def convert_shards(shards, split, img_dir, mask_dir, start=0, max_rows=0):
    rows = []
    idx = start
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=8, columns=['image', 'semantic_segmentation']):
            imgs = batch.column('image').to_pylist()
            segs = batch.column('semantic_segmentation').to_pylist()
            for img_rec, seg_rec in zip(imgs, segs):
                raw = img_rec['bytes']
                digest = hashlib.md5(raw).hexdigest()
                img = Image.open(io.BytesIO(raw)).convert('RGB').resize((W, H), Image.BILINEAR)
                seg = Image.open(io.BytesIO(seg_rec['bytes']))
                seg = np.array(seg.convert('RGB'))[:, :, 0]
                seg = np.array(Image.fromarray(seg).resize((W, H), Image.NEAREST))
                train_ids = labelids_to_trainids(seg)
                name = '%06d' % idx
                img.save(os.path.join(img_dir, split, name + '.jpg'), quality=92, optimize=True)
                Image.fromarray(train_ids).save(os.path.join(mask_dir, split, name + '.png'), optimize=True)
                rows.append({'name': name, 'hash': digest})
                idx += 1
                if max_rows and len(rows) >= max_rows:
                    print('  %s done -> %d rows' % (os.path.basename(shard), idx - start), flush=True)
                    return rows
        print('  %s done -> %d rows' % (os.path.basename(shard), idx - start), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=r'E:\street_seg\data\raw')
    ap.add_argument('--out', default=r'E:\street_seg\data')
    ap.add_argument('--max-rows', type=int, default=0, help='smoke test: only convert N rows per split')
    ap.add_argument('--only', default='all', choices=['all', 'train', 'val'])
    args = ap.parse_args()

    img_dir = os.path.join(args.out, 'img')
    mask_dir = os.path.join(args.out, 'mask')
    for split in ('train', 'val'):
        os.makedirs(os.path.join(img_dir, split), exist_ok=True)
        os.makedirs(os.path.join(mask_dir, split), exist_ok=True)

    train_shards, val_shards, test_shards = shard_urls()
    pick = lambda names: [os.path.join(args.raw, f) for f in names
                          if os.path.exists(os.path.join(args.raw, f))]
    train_shards, val_shards, test_shards = pick(train_shards), pick(val_shards), pick(test_shards)
    if not val_shards:
        print('WARNING: no validation shards found, falling back to test shards '
              '(official test masks carry no ground truth -> unusable for mIoU)')
        val_shards = test_shards
    print('train shards %d, val shards %d' % (len(train_shards), len(val_shards)))

    if args.only in ('all', 'train'):
        print('[train]')
        train_rows = convert_shards(train_shards, 'train', img_dir, mask_dir, start=0, max_rows=args.max_rows)
    else:
        train_rows = []
    if args.only in ('all', 'val'):
        print('[val]')
        val_rows = convert_shards(val_shards, 'val', img_dir, mask_dir, start=0, max_rows=args.max_rows)
    else:
        val_rows = []

    train_hashes = {r['hash'] for r in train_rows}
    dropped = 0
    kept = []
    for r in val_rows:
        if r['hash'] in train_hashes:
            for p in (os.path.join(img_dir, 'val', r['name'] + '.jpg'),
                      os.path.join(mask_dir, 'val', r['name'] + '.png')):
                if os.path.exists(p):
                    os.remove(p)
            dropped += 1
        else:
            kept.append(r['name'])

    meta = {
        'image_size': [H, W],
        'train': len(train_rows) if train_rows else 'skipped',
        'val': len(kept),
        'val_dropped_duplicates': dropped,
        'source': 'hf-mirror.com/datasets/Chris1/cityscapes_segmentation',
        'note': 'official train shards -> train, official validation shards -> val '
                '(the test split has no ground truth, it is not used); duplicates removed by content hash',
    }
    with open(os.path.join(args.out, 'splits.json'), 'w', encoding='utf-8') as f:
        json.dump({'train': [r['name'] for r in train_rows] if train_rows else _disk(img_dir, 'train'),
                   'val': kept, 'meta': meta}, f, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

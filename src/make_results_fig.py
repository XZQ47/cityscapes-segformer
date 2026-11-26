# -*- coding: utf-8 -*-
"""把 results/eval_*.json 画成 mIoU 对比柱状图（只用指标，不含任何数据集图像）。"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(RESULTS, "figs", "miou_compare.png")

ORDER = ["b0scratch_none", "official_b0_none", "b0ft_none", "b0ft_full",
         "official_b2_none", "b2ft_none", "b2ft_full"]
LABEL = {
    "b0scratch_none": "B0\nscratch",
    "official_b0_none": "B0\nofficial",
    "b0ft_none": "B0\nfinetune",
    "b0ft_full": "B0 ft\n+TTA",
    "official_b2_none": "B2\nofficial",
    "b2ft_none": "B2\nfinetune",
    "b2ft_full": "B2 ft\n+TTA",
}


def load():
    rows = {}
    for f in sorted(glob.glob(os.path.join(RESULTS, "eval_*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        tag = os.path.basename(f)[5:-5]
        rows[tag] = d
    return rows


def main():
    rows = load()
    keys = [k for k in ORDER if k in rows] or sorted(rows)
    miou = [rows[k]["miou"] * 100 for k in keys]
    pix = [rows[k].get("pixel_acc", 0) * 100 for k in keys]

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
    x = range(len(keys))
    b1 = ax.bar([i - 0.2 for i in x], miou, width=0.38, label="mIoU", color="#2E6DC0")
    b2 = ax.bar([i + 0.2 for i in x], pix, width=0.38, label="pixel acc", color="#7FB2E5")
    ax.bar_label(b1, fmt="%.2f", fontsize=8)
    ax.bar_label(b2, fmt="%.2f", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels([LABEL.get(k, k) for k in keys], fontsize=8.5)
    ax.set_ylim(55, 100)
    ax.set_ylabel("%")
    ax.set_title("Cityscapes val @1024x512 (500 imgs): SegFormer B0 vs B2", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT)
    print("saved", OUT, "keys:", keys)


if __name__ == "__main__":
    main()

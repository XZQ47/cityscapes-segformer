# Cityscapes 街景语义分割 · SegFormer 复现与改进

在 **Cityscapes 19 类**（2975 训练 / 500 官方验证）上，用 HuggingFace `transformers`
的 **SegFormer** 做街景语义分割，并在 512×512 裁剪训练 + 半分辨率（1024×512）评测的统一协议下，
量化三件事的收益：**TTA（翻转/多尺度）**、**骨干规模（B0→B2）**、**初始化方式（ImageNet 主干 vs Cityscapes 预训练）**。

全部数字都在本机 **RTX 3060 Laptop（6GB）** 上实测，`src/` 里可一键复现。

## 结果（2026-11-24，val = 官方 500 张，协议见下）

![Cityscapes val mIoU comparison](results/figs/miou_compare.png)

| 配置 | TTA | mIoU | 像素准确率 | 说明 |
|---|---|---|---|---|
| B0 从头训 40 epoch @512 | none | 0.6577 | 0.9393 | 只用 ImageNet 主干，14,840 iter |
| B0 从头训 40 epoch @512 | flip / ms / full | 0.6621 / 0.6618 / 0.6654 | 0.9415 | TTA +0.8 |
| 官方 B0 权重（零样本） | none | 0.6902 | 0.9435 | 作者 1024² 自报 76.2 |
| B0 微调 10 epoch @512 | none / flip / full | 0.7018 / 0.7039 / **0.7073** | 0.9494 | 同等算力下最"划算"的一档 |
| 官方 B2 权重（零样本） | none | 0.7308 | 0.9501 | 作者 1024² 自报 81.3 |
| B2 微调 10 epoch @512 | none | 0.7521 | 0.9565 | 单模型最佳 |
| B2 微调 10 epoch @512 | flip | 0.7567 | 0.9571 | +0.46 |
| B2 微调 10 epoch @512 | full | **0.7630** | 0.9585 | 三尺度 × 翻转，+1.09 |

延迟（RTX 3060 Laptop，batch=1，1024×512，50 次 p50/p95）：

| 模型 | 参数 | fp32 p50 | fp16 p50 | fp16 吞吐 |
|---|---|---|---|---|
| B0（微调后） | 3.7M enc + head | 22.3 ms | 18.4 ms | 54.2 img/s |
| B2（微调后） | 27.4M enc + head | 78.5 ms | 56.0 ms | 17.8 img/s |

三条可讲的结论：

1. **同一协议下，微调 + TTA 把 69.0 → 76.3，+7.3 点**（官方 B0 零样本 → B2 微调 + 全 TTA）。
   其中 TTA 不需要重训就有 +1.1（0.7521 → 0.7630），是最便宜的一档。
2. **两个都微调 10 epoch 时，B0 只涨 1.2 点（69.02→70.18），B2 涨 2.1 点（73.08→75.21）**——
   容量越大、微调收益越大；而 B0 从头训 40 epoch 只有 65.77，说明「预训练权重」比「自己多训几轮」值钱。
3. **精度换延迟**：B2 比 B0 高 5.6 点 mIoU，但 fp16 单图 18.4ms → 56.0ms（3.0×）。
   实时性优先选 B0+微调+TTA，精度优先选 B2。

（`python src/collect.py --write` 会把 `results/*.json` 重新汇总成 `results/summary.md`，上表即由它生成。）

## 为什么统一用 1024×512 评测

Cityscapes 原图 2048×1024。官方 SegFormer 在 1024×1024 输入下报 76.2 mIoU（B0），
但 6GB 显存做 1024×1024 训练需要梯度累积/下采样，评测也慢。
本仓库统一：

- 训练：随机缩放（0.75–1.0）+ 随机 512×512 裁剪、水平翻转、光度扰动；
- 评测：整图缩放到 **1024×512** 一次前向 + 双线性上采样 logits。

代价是细长目标（杆、标志、行人）会掉点，所以这里所有模型都在**同一协议**下比较——
跨论文比较请回到 1024×1024 全分辨率。

## 数据

镜像：`hf-mirror.com/datasets/Chris1/cityscapes_segmentation`（parquet，train 14 分片 + validation 3 分片，
未使用 test 分片——官方 test 集没有标注，掩码全是 ignore，用它算 mIoU 会得到 0）。

`src/prepare.py` 把 parquet 转成 `data/img|mask/{train,val}`：

- 图像尺寸减半存 1024×512（JPEG q92），掩码存 **trainIds**（19 类，255=ignore）；
- 镜像把 labelId 掩码三通道复制在 RGB 里，取 `[:,:,0]` 还原；
- 用图像内容 md5 去重，防止 train/val 泄漏。

## 方法

| 项 | 设置 |
|---|---|
| 模型 | `SegformerForSemanticSegmentation`，19 类，读取 `nvidia/mit-b0`（ImageNet 主干）或官方 Cityscapes 权重 |
| 优化 | AdamW，主干 lr 6e-5、解码头 ×10，wd 0.01，poly 衰减 + 500 iter warmup |
| 精度 | AMP(fp16) + GradScaler，梯度裁剪 1.0 |
| 批 | batch 8 × 512×512（B0，约 3.6GB 显存） |
| 选择 | 每 epoch 在 250 张验证子集上选 best |
| TTA | `flip` = 翻转平均；`ms` = 0.75/1.0/1.25 三尺度；`full` = 三尺度 × 翻转 |
| 加权 | `--loss wbce`：逆平方根类频率权重（补稀有类） |

## 复现

```powershell
# 0) 环境（复用已有的 conda env，装两个依赖）
conda activate defect
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple pyarrow transformers
$env:HF_ENDPOINT = 'https://hf-mirror.com'

# 1) 下载 parquet（脚本见 scripts/fetch_data.ps1）+ 转成图像树
python src/prepare.py

# 2) 从头训练 B0
python src/train.py --model nvidia/mit-b0 --epochs 40 --batch-size 8 --out runs/b0_512_ce

# 3) 评测：无 TTA / 翻转 / 多尺度 / 全 TTA
python src/evaluate.py --ckpt runs/b0_512_ce/best.pt --tta none --out results/eval_b0_none.json
python src/evaluate.py --ckpt runs/b0_512_ce/best.pt --tta flip --out results/eval_b0_flip.json
python src/evaluate.py --ckpt runs/b0_512_ce/best.pt --tta ms   --out results/eval_b0_ms.json
python src/evaluate.py --ckpt runs/b0_512_ce/best.pt --tta full --out results/eval_b0_full.json

# 4) 延迟 + 可视化 + 汇总表
python src/predict.py --ckpt runs/b0_512_ce/best.pt --bench --tag b0
python src/viz.py --ckpt runs/b0_512_ce/best.pt --tta flip --n 6 --out results/figs/qual_b0.png
python src/collect.py --write
```

VS Code：打开 `street_seg.code-workspace`（或直接打开本目录），解释器选
`D:\anaconda\envs\defect\python.exe`；`tasks.json` 里已配好 7 个任务，`launch.json` 里 3 个调试配置。

## 工程要点

1. **parquet → 图像树**：parquet 单条 2.4MB（2048×1024 JPEG），每次训练都解压不现实，
   先离线转成 1024×512 JPEG，训练时只解码 512 高的图。
2. **掩码解码坑**：镜像的 labelId 掩码是「三通道相同」的 RGB PNG，直接 `convert('L')` 会拿到
   palette 索引而不是 labelId，必须取 `[:,:,0]` 再做 ID→trainId 映射。
3. **test 分片没有 GT**：用它当验证集会得到 mIoU=0（我踩过，`prepare.py` 现在会打印警告并拒绝）。
4. **splits.json 与磁盘不一致**：`prepare.py --only val` 会重写 splits，`data.py` 在键缺失时回退扫描目录。
5. **显存**：B0@512 需 3.6GB、B2@512 需 4.2GB，6GB 卡可跑 batch 8 / 4。

## 已知不足

- 未做 1024×1024 全分辨率评测，与官方论文数字不可直接比较；
- 只跑了单 seed，未报方差；
- 验证集是官方 500 张 val，没有用 test 集（test 无标注，需提交官方服务器）。

## 目录

```
src/cityscapes.py   19 类映射、调色板、混淆矩阵
src/prepare.py      parquet -> img/mask
src/data.py         数据集与增强
src/train.py        训练（AMP、poly、warmup、wbce）
src/evaluate.py     评测（none/flip/ms/full TTA）
src/predict.py      单图推理 + 延迟基准
src/viz.py          三联图（原图/GT/预测）
src/collect.py      汇总 results/*.json -> summary.md
```

## 数据来源与许可

本项目**不包含、也不分发**任何 Cityscapes 图像或分割掩码，仓库里只有代码、配置与指标结果。

- 数据集：**Cityscapes** — 官方地址 <https://www.cityscapes-dataset.com/>（需注册同意许可后下载）
- 许可：Cityscapes 为**非商业研究用途**授权，版权归 Daimler AG 等原始作者所有；商用需另行申请
- 本仓库实际使用的镜像：HuggingFace `Chris1/cityscapes_segmentation`（<https://huggingface.co/datasets/Chris1/cityscapes_segmentation>），
  仅为你避免注册流程的转载副本，**使用前请确认你已同意 Cityscapes 官方许可条款**
- 获取方式：`powershell -ExecutionPolicy Bypass -File scripts/fetch_data.ps1`，数据落到本地 `data/`（已被 `.gitignore` 排除）

本项目完成于 2026 年上学期（课程项目），代码于 2026-11 整理并开源。

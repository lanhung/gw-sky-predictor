# GW Sky Predictor 使用文档

## 1. 项目定位

`gw-sky-predictor` 是从 `gw-catalog` 中剥离出来的独立 sky 预测项目。它只负责：

```text
waveform / embedding -> sky direction 或 skymap
predicted sky -> sky overlap feature
```

下游是否做 catalog rerank，由外部项目决定。

## 2. 安装

```bash
cd /root/work/gw-sky-predictor
python -m pip install -e .
```

如果要训练 `Grid18SkyMapCNN`，环境需要安装 PyTorch。

## 3. 模型说明

### 3.1 EmbeddingSkyRegressor

用途：快速判断 waveform embedding 是否包含 sky 信息。

输入：

```text
embedding: [N, D]
ra/dec label: [N]
```

输出：

```text
predicted unit vector: [N, 3]
validation angular error
sigma_rad for Gaussian overlap
```

运行：

```bash
python scripts/train_embedding_sky.py \
  --gw-catalog-root /root/autodl-tmp/gw-catalog \
  --detector LIGO \
  --mode noisy \
  --family SIS \
  --out-dir runs/embedding_sky
```

输出：

```text
runs/embedding_sky/ligo_noisy_sis/summary.json
runs/embedding_sky/ligo_noisy_sis/val_sky_mu.npy
runs/embedding_sky/ligo_noisy_sis/test_sky_mu.npy
```

### 3.2 Grid18SkyMapCNN

用途：从 waveform 直接预测 coarse skymap。

输入：

```text
waveform tensor: [channels, time]
```

输出：

```text
18 x 36 sky probability map
```

训练 label：

```text
true ra/dec -> soft grid skymap label
```

运行：

```bash
python scripts/train_grid18_skymap.py \
  --gw-catalog-root /root/autodl-tmp/gw-catalog \
  --detector LIGO \
  --mode noisy \
  --family SIS \
  --epochs 14 \
  --out-dir runs/grid18_skymap
```

输出：

```text
runs/grid18_skymap/ligo_noisy_sis/grid_skymap_cnn.pt
runs/grid18_skymap/ligo_noisy_sis/grid_skymap_cnn_history.csv
runs/grid18_skymap/ligo_noisy_sis/summary.json
runs/grid18_skymap/ligo_noisy_sis/val_skymap_prob.npy
runs/grid18_skymap/ligo_noisy_sis/test_skymap_prob.npy
```

### 3.3 PairSkyOverlapRegressor

用途：不先预测单事件 sky，而是直接预测 pair-level sky overlap。

输入：

```text
event waveform stats
event embedding
sampled pair indices
target log sky overlap
```

输出：

```text
predicted pair log sky overlap
```

当前提供核心类：

```python
from sky_predictor.pair_overlap import PairSkyOverlapRegressor
```

端到端采样逻辑需要根据数据集接入。原始参考脚本：

```text
gw-catalog/scripts/experiments/47_ligo_pair_sky_overlap_predictor.py
```

## 4. 重要约束

1. `ra/dec` 只能作为监督标签，不应作为 rerank 输入。
2. rerank 应使用 predicted sky direction、predicted skymap overlap 或 predicted pair overlap。
3. Grid18 是 coarse skymap，不是 detector-grade HEALPix localization。
4. 如果用于论文主实验，需要和 true-sky oracle 分开报告。

## 5. 与 gw-catalog 的关系

本项目模型代码独立；但当前 CLI 为了复用旧数据 split/checkpoint/cache，提供了：

```text
sky_predictor/adapters/gw_catalog.py
```

使用时传入：

```bash
--gw-catalog-root /root/autodl-tmp/gw-catalog
```

后续可以替换 adapter，让项目读取其他数据源。

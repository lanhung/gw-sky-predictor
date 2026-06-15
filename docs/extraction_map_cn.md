# sky 预测模型剥离映射

生成时间：2026-06-15

## 1. 剥离目标

原 `gw-catalog` 中 sky 预测代码分散在多个 experiment 脚本中，主要问题是：

```text
sky model
catalog rerank
数据加载
结果写表
```

都混在一起，不方便单独调试、复用或替换模型。

本项目 `/root/work/gw-sky-predictor` 将 sky 预测相关代码剥离为独立包：

```text
sky_predictor/
```

保留与 `gw-catalog` 的可选 adapter，但模型本身不再依赖 experiment 脚本。

## 2. 原始脚本来源

| 原脚本 | 作用 | 新模块 |
|---|---|---|
| `39_waveform_predicted_skymap_rerank.py` | embedding -> sky unit vector Ridge baseline | `sky_predictor/embedding_sky.py`, `sky_predictor/geometry.py`, `sky_predictor/overlap.py` |
| `41_toy_skymapnet_overlap_rerank.py` | coarse skymap / map overlap 思路 | `sky_predictor/overlap.py` |
| `47_ligo_pair_sky_overlap_predictor.py` | pair-level predicted sky overlap regressor | `sky_predictor/pair_overlap.py` |
| `49_ligo_cnn_sky_predictor_rerank.py` | waveform CNN sky predictor | `sky_predictor/grid18_cnn.py` 的 CNN 训练结构参考 |
| `50_ligo_grid_skymap_predictor_rerank.py` | grid skymap predictor | `sky_predictor/grid18_cnn.py` |
| `51_ligo_sis_resnet_grid18_skymap_rerank.py` | ResNet grid18 skymap predictor 主版本 | `sky_predictor/grid18_cnn.py` |

## 3. 当前独立项目结构

```text
gw-sky-predictor/
  pyproject.toml
  README.md
  sky_predictor/
    geometry.py
    overlap.py
    embedding_sky.py
    grid18_cnn.py
    pair_overlap.py
    rerank.py
    adapters/
      gw_catalog.py
  scripts/
    train_embedding_sky.py
    train_grid18_skymap.py
    train_pair_overlap.py
  docs/
    extraction_map_cn.md
```

## 4. 三条模型线

### 4.1 EmbeddingSkyRegressor

输入：

```text
waveform / matching embedding
```

输出：

```text
predicted sky unit vector: x, y, z
```

模型：

```text
StandardScaler + RidgeCV
```

用途：

```text
最轻量 baseline
可快速评估 embedding 是否包含 sky 信息
```

CLI：

```bash
python scripts/train_embedding_sky.py \
  --gw-catalog-root /root/autodl-tmp/gw-catalog \
  --detector LIGO \
  --mode noisy \
  --family SIS
```

### 4.2 Grid18SkyMapCNN

输入：

```text
waveform tensor
```

输出：

```text
18 x 36 coarse sky probability map
```

模型：

```text
1D residual CNN + attention pooling + linear skymap head
```

训练 label：

```text
true ra/dec -> soft 18x36 skymap label
```

注意：

```text
true ra/dec 只作为监督标签，不作为 rerank 输入。
```

CLI：

```bash
python scripts/train_grid18_skymap.py \
  --gw-catalog-root /root/autodl-tmp/gw-catalog \
  --detector LIGO \
  --mode noisy \
  --family SIS \
  --epochs 14
```

### 4.3 PairSkyOverlapRegressor

输入：

```text
event feature_i
event feature_j
```

输出：

```text
predicted log sky overlap
```

模型：

```text
event waveform_stats + embedding -> PCA event space
pair features: abs(z_i-z_j), z_i*z_j
HistGradientBoostingRegressor
```

用途：

```text
直接学习 pair-level sky overlap，避免先预测单事件方向。
```

当前 CLI 只提供入口说明，端到端数据采样需要按具体数据集接入：

```bash
python scripts/train_pair_overlap.py --note
```

## 5. 与 rerank 的关系

本项目只负责 sky 预测和 sky overlap feature 生成。下游 catalog rerank 可以使用：

```text
predicted_log_sky_overlap
predicted_grid_skymap_overlap
sky unit vector Gaussian overlap
```

再与：

```text
log1p_delta_time_obs
waveform_score
waveform_reciprocal_rank
```

拼成 pair feature，交给 HGB/LightGBM/weighted-sum 等 reranker。

## 6. 当前保留的 gw-catalog adapter

`sky_predictor/adapters/gw_catalog.py` 只做轻量适配：

```text
把 gw-catalog checkout 加入 sys.path
读取原 experiment 39 的 JOBS
复用已有 split / embedding / score cache
```

这样项目可以独立维护，同时还能快速复用之前的 gw-catalog 数据和 checkpoint。

## 7. 后续建议

1. 把 `train_pair_overlap.py` 补成完整端到端 CLI。
2. 把 waveform feature extractor 从 `44_waveform_feature_skymap_predictor.py` 进一步剥离到本项目。
3. 加入 checkpoint load/evaluate CLI。
4. 加入 unit tests：geometry、overlap、grid label normalization。
5. 如果后续要替代当前 observed-sky approximation，应把 Grid18 升级为 HEALPix skymap 输出。

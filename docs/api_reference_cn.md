# API 参考

## `sky_predictor.geometry`

| 函数 | 说明 |
|---|---|
| `unit_vectors_from_radec(ra, dec)` | RA/Dec 转三维单位向量 |
| `unit_vectors(obs)` | 从 DataFrame 的 `ra/dec` 列生成单位向量 |
| `normalize_vectors(x)` | 行向量归一化 |
| `angular_sep_from_unit(a, b)` | 单位向量之间的大圆角距离 |
| `radec_from_unit(vec)` | 单位向量转回 RA/Dec |

## `sky_predictor.overlap`

| 函数 | 说明 |
|---|---|
| `log_gaussian_overlap_from_unit` | 两个圆形 Gaussian sky posterior 的 log overlap |
| `grid_centers` | 生成 RA/Dec 网格中心 |
| `grid_center_units` | 生成网格中心单位向量 |
| `soft_skymap_labels` | true RA/Dec 生成 soft skymap label |
| `map_center_error` | skymap 质心与 true RA/Dec 的角误差 |
| `log_map_overlap` | 两个离散 skymap 的 log dot overlap |

## `sky_predictor.embedding_sky`

### `EmbeddingSkyRegressor`

方法：

```python
fit(train_obs, train_emb, val_obs, val_emb)
predict_unit(emb)
```

用于 embedding 到 sky unit vector 的 Ridge baseline。

## `sky_predictor.grid18_cnn`

### `GridSpec`

默认：

```python
GridSpec(ra_bins=36, dec_bins=18, soft_sigma_rad=0.28)
```

### `Grid18SkyMapCNN`

输入 waveform tensor，输出 `18*36` logits。

### 工具函数

```python
predict_maps(model, ds)
train_grid_model(train_ds, train_obs, val_ds, val_obs, out_dir)
```

## `sky_predictor.pair_overlap`

### `PairSkyOverlapRegressor`

方法：

```python
fit_event_space(stats_x, emb)
transform_event_space(stats_x, emb)
fit_overlap(z, a, c, y_log_overlap)
predict_overlap(z, a, c)
```

用于 pair-level predicted sky overlap。

## `sky_predictor.rerank`

| 函数 | 说明 |
|---|---|
| `row_ranks(scores)` | score matrix 转 rank matrix |
| `train_hgb_reranker(x, y)` | 训练 HGB pair reranker |
| `full_catalog_ranks_from_predictor` | full-catalog 分块推理并计算 true partner rank |
| `retrieval_metrics(ranks)` | R@K / median rank 指标 |

# GW Sky Predictor

This is a standalone extraction of the sky-prediction models previously developed inside `gw-catalog/scripts/experiments`.

The project separates sky prediction from catalog reranking:

```text
waveform / embedding
  -> sky model
  -> predicted sky direction or grid skymap
  -> sky overlap feature
  -> optional catalog reranker
```

## Included Models

1. `EmbeddingSkyRegressor`
   - Source: experiment `39_waveform_predicted_skymap_rerank.py`
   - Input: waveform/matching embedding
   - Output: predicted unit vector `(x, y, z)`
   - Model: `StandardScaler + RidgeCV`

2. `Grid18SkyMapCNN`
   - Source: experiment `51_ligo_sis_resnet_grid18_skymap_rerank.py`
   - Input: waveform tensor
   - Output: `18 x 36` sky probability map
   - Model: 1D residual CNN

3. `PairSkyOverlapRegressor`
   - Source: experiment `47_ligo_pair_sky_overlap_predictor.py`
   - Input: pair event features
   - Output: predicted log sky overlap
   - Model: PCA event features + `HistGradientBoostingRegressor`

## Directory Layout

```text
sky_predictor/
  geometry.py              # RA/Dec, unit vectors, angular distance
  overlap.py               # Gaussian and grid skymap overlap
  embedding_sky.py         # Ridge embedding -> sky unit vector
  grid18_cnn.py            # waveform -> grid18 skymap CNN
  pair_overlap.py          # pair-level predicted sky overlap
  rerank.py                # optional pair-feature reranker helpers
  adapters/gw_catalog.py   # optional adapter for gw-catalog data
scripts/
  train_embedding_sky.py
  train_grid18_skymap.py
  train_pair_overlap.py
```

## Relationship To `gw-catalog`

The model code is independent. The adapter in `sky_predictor/adapters/gw_catalog.py` can load data from an existing `gw-catalog` checkout when you pass `--gw-catalog-root`.

This keeps sky prediction code reusable while preserving compatibility with the original experiment data.

## Notes

- `ra/dec` are supervised labels for training/evaluating the sky predictor.
- Downstream reranking should use predicted sky direction/skymap overlap, not direct true `ra/dec`.
- The grid18 model is a coarse skymap predictor, not a detector-grade HEALPix localization pipeline.

## Quick Start

Install the package in editable mode:

```bash
cd /path/to/gw-sky-predictor
python -m pip install -e .
```

Run the lightest baseline against an existing `gw-catalog` checkout:

```bash
python scripts/train_embedding_sky.py \
  --gw-catalog-root /root/autodl-tmp/gw-catalog \
  --detector LIGO \
  --mode noisy \
  --family SIS \
  --out-dir runs/embedding_sky
```

Train the grid18 waveform-to-skymap model:

```bash
python scripts/train_grid18_skymap.py \
  --gw-catalog-root /root/autodl-tmp/gw-catalog \
  --detector LIGO \
  --mode noisy \
  --family SIS \
  --epochs 14 \
  --out-dir runs/grid18_skymap
```

The package is designed so model code can be reused without `gw-catalog`; only the CLI data-loading adapter depends on an existing `gw-catalog` checkout.

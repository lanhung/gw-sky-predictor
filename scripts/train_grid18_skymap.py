from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sky_predictor.adapters.gw_catalog import load_experiment_base
from sky_predictor.grid18_cnn import GridSpec, predict_maps, train_grid_model
from sky_predictor.overlap import map_center_error


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gw-catalog-root", type=Path, required=True)
    parser.add_argument("--detector", default="LIGO")
    parser.add_argument("--mode", default="noisy")
    parser.add_argument("--family", default="SIS")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/grid18_skymap"))
    args = parser.parse_args()

    base = load_experiment_base(args.gw_catalog_root)
    job = next(j for j in base.JOBS if j["detector"] == args.detector and j["mode"] == args.mode and j["family"] == args.family)
    out_dir = args.out_dir / f"{args.detector.lower()}_{args.mode}_{args.family.lower()}"

    _, train_time, train_gt, train_emb, train_scores = base.load_split(job, "train", out_dir / "train")
    train_raw, _, _, _, _ = base.load_split(job, "train", out_dir / "train")
    val_raw, _, _, _, _ = base.load_split(job, "val", out_dir / "val")
    test_raw, _, _, _, _ = base.load_split(job, "test", out_dir / "test")

    # Reuse gw-catalog EvaluationSet through base.load_split cache side effects.
    # The original function returns raw/time/gt/emb/scores but not ds, so use experiment 51
    # for full dataset access when this CLI is run against gw-catalog.
    exp51 = __import__("importlib").import_module("importlib").import_module("scripts.experiments.51_ligo_sis_resnet_grid18_skymap_rerank")
    _, train_ds, train_raw, _, _, _ = exp51.load_pack(job, "train", out_dir / "train", False)
    _, val_ds, val_raw, _, _, _ = exp51.load_pack(job, "val", out_dir / "val", False)
    _, test_ds, test_raw, _, _, _ = exp51.load_pack(job, "test", out_dir / "test", False)

    grid = GridSpec()
    model, best, history = train_grid_model(train_ds, train_raw, val_ds, val_raw, out_dir, grid=grid, epochs=args.epochs)
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    val_prob = predict_maps(model, val_ds, device=device)
    test_prob = predict_maps(model, test_ds, device=device)
    val_err = map_center_error(val_prob, val_raw, grid.center_unit)
    test_err = map_center_error(test_prob, test_raw, grid.center_unit)
    np.save(out_dir / "val_skymap_prob.npy", val_prob)
    np.save(out_dir / "test_skymap_prob.npy", test_prob)
    summary = {
        "detector": args.detector,
        "mode": args.mode,
        "family": args.family,
        "model": "Grid18SkyMapCNN",
        "best": {k: v for k, v in best.items() if k != "state"},
        "val_mean_error_rad": float(val_err.mean()),
        "val_median_error_rad": float(np.median(val_err)),
        "test_mean_error_rad": float(test_err.mean()),
        "test_median_error_rad": float(np.median(test_err)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

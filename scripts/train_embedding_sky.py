from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sky_predictor.adapters.gw_catalog import load_experiment_base
from sky_predictor.embedding_sky import EmbeddingSkyRegressor
from sky_predictor.overlap import log_gaussian_overlap_from_unit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gw-catalog-root", type=Path, required=True)
    parser.add_argument("--detector", default="LIGO")
    parser.add_argument("--mode", default="noisy")
    parser.add_argument("--family", default="SIS")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/embedding_sky"))
    args = parser.parse_args()

    base = load_experiment_base(args.gw_catalog_root)
    job = next(j for j in base.JOBS if j["detector"] == args.detector and j["mode"] == args.mode and j["family"] == args.family)
    out_dir = args.out_dir / f"{args.detector.lower()}_{args.mode}_{args.family.lower()}"
    train_raw, _, _, train_emb, _ = base.load_split(job, "train", out_dir / "train")
    val_raw, _, _, val_emb, _ = base.load_split(job, "val", out_dir / "val")
    test_raw, _, _, test_emb, _ = base.load_split(job, "test", out_dir / "test")

    model = EmbeddingSkyRegressor()
    info = model.fit(train_raw, train_emb, val_raw, val_emb)
    test_mu = model.predict_unit(test_emb)
    val_mu = model.predict_unit(val_emb)
    row = {
        "detector": args.detector,
        "mode": args.mode,
        "family": args.family,
        "model": "EmbeddingSkyRegressor(StandardScaler+RidgeCV)",
        **info.__dict__,
        "n_train": int(len(train_raw)),
        "n_val": int(len(val_raw)),
        "n_test": int(len(test_raw)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "val_sky_mu.npy", val_mu)
    np.save(out_dir / "test_sky_mu.npy", test_mu)
    (out_dir / "summary.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()

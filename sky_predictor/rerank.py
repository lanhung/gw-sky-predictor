from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def row_ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, axis=1)
    ranks = np.empty_like(order, dtype=np.int32)
    ranks[np.arange(scores.shape[0])[:, None], order] = np.arange(1, scores.shape[1] + 1, dtype=np.int32)
    return ranks


def train_hgb_reranker(x: np.ndarray, y: np.ndarray) -> tuple[HistGradientBoostingClassifier, float]:
    clf = HistGradientBoostingClassifier(
        max_iter=320,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1e-4,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(x, y)
    auc = float(roc_auc_score(y, clf.predict_proba(x)[:, 1]))
    return clf, auc


def full_catalog_ranks_from_predictor(
    predict_block,
    gt: np.ndarray,
    n: int,
    chunk_rows: int = 48,
) -> np.ndarray:
    valid = np.flatnonzero(gt >= 0)
    out = []
    for start in range(0, len(valid), chunk_rows):
        rows = valid[start:start + chunk_rows]
        pred = predict_block(rows)
        pred[np.arange(len(rows)), rows] = -np.inf
        true = pred[np.arange(len(rows)), gt[rows].astype(int)]
        out.extend((1 + np.sum(pred > true[:, None], axis=1)).tolist())
    return np.asarray(out, dtype=np.int32)


def retrieval_metrics(ranks: np.ndarray) -> dict:
    return {
        "r@1": float(np.mean(ranks <= 1)),
        "r@5": float(np.mean(ranks <= 5)),
        "r@10": float(np.mean(ranks <= 10)),
        "r@50": float(np.mean(ranks <= 50)),
        "r@100": float(np.mean(ranks <= 100)),
        "r@500": float(np.mean(ranks <= 500)),
        "median_rank": float(np.median(ranks)),
    }

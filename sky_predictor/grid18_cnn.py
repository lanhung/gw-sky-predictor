from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .overlap import grid_center_units, map_center_error, soft_skymap_labels


@dataclass(frozen=True)
class GridSpec:
    """Coarse rectangular sky grid configuration.

    The default 18 x 36 grid matches the original LIGO SIS grid18 experiments.
    """
    ra_bins: int = 36
    dec_bins: int = 18
    soft_sigma_rad: float = 0.28

    @property
    def n_pix(self) -> int:
        return self.ra_bins * self.dec_bins

    @property
    def center_unit(self) -> np.ndarray:
        return grid_center_units(self.ra_bins, self.dec_bins)


class SkyMapDataset(Dataset):
    """Wrap a waveform dataset with soft skymap labels."""
    def __init__(self, waveform_ds: Dataset, raw_obs: pd.DataFrame, grid: GridSpec) -> None:
        self.waveform_ds = waveform_ds
        self.y = soft_skymap_labels(raw_obs, grid.center_unit, sigma=grid.soft_sigma_rad)

    def __len__(self) -> int:
        return len(self.waveform_ds)

    def __getitem__(self, idx: int):
        return self.waveform_ds[idx], torch.from_numpy(self.y[idx])


class ResidualBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, stride: int = 1, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        pad = dilation * (kernel // 2)
        self.main = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_ch, out_ch, kernel, stride=1, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm1d(out_ch),
        )
        self.skip = nn.Identity() if in_ch == out_ch and stride == 1 else nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
            nn.BatchNorm1d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.main(x) + self.skip(x))


class Grid18SkyMapCNN(nn.Module):
    """Residual 1D CNN that maps waveform tensors to coarse sky probability maps."""
    def __init__(self, in_channels: int = 2, n_pix: int = 18 * 36) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 48, 31, stride=4, padding=15, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
        )
        self.net = nn.Sequential(
            ResidualBlock1D(48, 64, 25, stride=4, dropout=0.05),
            ResidualBlock1D(64, 96, 19, stride=4, dropout=0.05),
            ResidualBlock1D(96, 128, 15, stride=2, dropout=0.08),
            ResidualBlock1D(128, 192, 11, stride=2, dropout=0.08),
            ResidualBlock1D(192, 256, 9, stride=2, dropout=0.10),
            ResidualBlock1D(256, 256, 7, stride=1, dilation=2, dropout=0.10),
            ResidualBlock1D(256, 256, 5, stride=1, dilation=4, dropout=0.10),
        )
        self.attn = nn.Sequential(nn.Conv1d(256, 64, 1), nn.GELU(), nn.Conv1d(64, 1, 1))
        self.head = nn.Sequential(
            nn.Linear(256 * 3, 512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, n_pix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.net(self.stem(x.float()))
        w = torch.softmax(self.attn(y), dim=-1)
        pooled = torch.cat([(y * w).sum(dim=-1), y.mean(dim=-1), y.amax(dim=-1)], dim=1)
        return self.head(pooled)


def predict_maps(model: nn.Module, ds: Dataset, device: str = "cpu", batch_size: int = 512) -> np.ndarray:
    """Run a trained skymap model and return normalized probability maps."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    outs = []
    model.eval()
    with torch.no_grad():
        for x in loader:
            outs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


def train_grid_model(
    train_ds: Dataset,
    train_obs: pd.DataFrame,
    val_ds: Dataset,
    val_obs: pd.DataFrame,
    out_dir: Path,
    grid: GridSpec = GridSpec(),
    epochs: int = 14,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[Grid18SkyMapCNN, dict, list[dict]]:
    """Train the grid skymap CNN using KL divergence to soft sky labels."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader = DataLoader(SkyMapDataset(train_ds, train_obs, grid), batch_size=batch_size, shuffle=True, num_workers=0)
    val_true = soft_skymap_labels(val_obs, grid.center_unit, sigma=grid.soft_sigma_rad)
    model = Grid18SkyMapCNN(in_channels=int(train_ds[0].shape[0]), n_pix=grid.n_pix).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best = {"val_kl": 999.0, "val_mean_err": 999.0, "state": None, "epoch": 0}
    history = []
    eps = 1e-8
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            loss = F.kl_div(F.log_softmax(model(x), dim=1), y, reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        sched.step()
        val_prob = predict_maps(model, val_ds, device=device)
        kl = float(np.mean(np.sum(val_true * (np.log(np.maximum(val_true, eps)) - np.log(np.maximum(val_prob, eps))), axis=1)))
        err = map_center_error(val_prob, val_obs, grid.center_unit)
        row = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "val_kl": kl,
            "val_mean_err": float(err.mean()),
            "val_median_err": float(np.median(err)),
            "val_lt1": float(np.mean(err < 1.0)),
        }
        history.append(row)
        if row["val_mean_err"] < best["val_mean_err"]:
            best = {"val_kl": kl, "val_mean_err": row["val_mean_err"], "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": epoch}
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "best": best, "history": history, "grid": grid.__dict__}, out_dir / "grid_skymap_cnn.pt")
    pd.DataFrame(history).to_csv(out_dir / "grid_skymap_cnn_history.csv", index=False)
    return model, best, history

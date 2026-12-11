"""Phase 2: PyTorch MLP + TCN on the phase-1 splits.

Runs unchanged on a local machine or a Kaggle GPU notebook (Tesla T4):
  python phase2/train_torch.py --data data/processed/hourly.csv.gz --out results_phase2

Both models use exactly the phase-1 features/splits (src/features.py) so the
comparison against the baselines is apples-to-apples. The TCN consumes a
72-hour window ending at the target hour: forecast/calendar channels are
known day-ahead for the whole window, while the price channel is shifted by
24h so no price from the delivery day itself can leak in.

Saves metrics.json and predictions.csv.gz in --out. Target is standardised
with train statistics; loss is Huber (robust to price spikes).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import FEATURES, TARGET, add_features, load_dataset, split_masks  # noqa: E402

SEQ_LEN = 72
SEQ_CHANNELS = ["fc_load_mw", "fc_wind_solar_mw", "fc_residual_load_mw",
                "fc_renewable_share", "hour_sin", "hour_cos", "is_weekend",
                "price_shift24"]


class TabularData(Dataset):
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class SequenceData(Dataset):
    """Windows ending at each usable row; built from the full frame so that
    validation/test windows may look back into the previous split's inputs
    (inputs only -- never the target of the delivery day)."""

    def __init__(self, channels: np.ndarray, positions: np.ndarray, y: np.ndarray):
        self.channels, self.positions, self.y = channels, positions, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        end = self.positions[i] + 1
        return self.channels[end - SEQ_LEN:end].T.copy(), self.y[i]


class MLP(nn.Module):
    def __init__(self, n_features: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        pad = 2 * dilation  # kernel 3, causal padding trimmed in forward
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=pad, dilation=dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.pad = pad

    def _causal(self, x, conv):
        return conv(x)[:, :, :x.size(2)]  # drop future positions

    def forward(self, x):
        h = self.drop(self.act(self._causal(x, self.conv1)))
        h = self.drop(self.act(self._causal(h, self.conv2)))
        return self.act(x + h)


class TCN(nn.Module):
    def __init__(self, n_channels: int, hidden: int = 64):
        super().__init__()
        self.inp = nn.Conv1d(n_channels, hidden, 1)
        self.blocks = nn.Sequential(*[TCNBlock(hidden, d) for d in (1, 2, 4, 8, 16)])
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):  # x: (batch, channels, SEQ_LEN)
        h = self.blocks(self.inp(x))
        return self.head(h[:, :, -1]).squeeze(-1)


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_model(model, train_ds, val_ds, device, epochs=60, lr=1e-3, wd=1e-4,
                batch=512, patience=8, seed=0):
    # NOTE: caller must set_seed() before constructing the model so that
    # weight initialisation is deterministic too.
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = nn.HuberLoss(delta=1.0)  # on standardised target
    gen = torch.Generator(); gen.manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, generator=gen)
    val_dl = DataLoader(val_ds, batch_size=4096)
    best_state, best_val, bad, best_epoch = None, np.inf, 0, -1
    for epoch in range(epochs):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            losses = [loss_fn(model(x.to(device)), y.to(device)).item() * len(y)
                      for x, y in val_dl]
            val_loss = float(np.sum(losses) / len(val_ds))
        sched.step(val_loss)
        if val_loss < best_val - 1e-5:
            best_val, bad, best_epoch = val_loss, 0, epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_val_huber": float(best_val), "best_epoch": int(best_epoch),
                   "epochs_run": int(epoch + 1)}


@torch.no_grad()
def predict(model, ds, device):
    model.eval()
    dl = DataLoader(ds, batch_size=4096)
    return np.concatenate([model(x.to(device)).cpu().numpy() for x, _ in dl])


def mae_rmse(y, pred):
    err = pred - y
    neg_y, neg_p = y < 0, pred < 0
    tp = int((neg_y & neg_p).sum()); fp = int((~neg_y & neg_p).sum()); fn = int((neg_y & ~neg_p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"n": int(len(y)), "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "median_ae": float(np.median(np.abs(err))),
            "bias": float(np.mean(err)),
            "neg_price_prevalence": float(neg_y.mean()),
            "neg_precision": float(precision), "neg_recall": float(recall),
            "neg_f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed/hourly.csv.gz")
    ap.add_argument("--out", default="results_phase2")
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    df = add_features(load_dataset(args.data))
    df["price_shift24"] = df[TARGET].shift(24)
    train_m, val_m, test_m = split_masks(df)
    usable = df[FEATURES + SEQ_CHANNELS + [TARGET]].notna().all(axis=1)
    masks = {"train": (train_m & usable).to_numpy(),
             "validation": (val_m & usable).to_numpy(),
             "test": (test_m & usable).to_numpy()}
    y_all = df[TARGET].to_numpy(dtype=np.float32)
    y_mean, y_std = y_all[masks["train"]].mean(), y_all[masks["train"]].std()
    y_std_all = (y_all - y_mean) / y_std

    # --- MLP on tabular features ---
    x = df[FEATURES].to_numpy(dtype=np.float32)
    mu, sd = x[masks["train"]].mean(0), x[masks["train"]].std(0) + 1e-9
    x = (x - mu) / sd
    mlp_ds = {s: TabularData(x[m], y_std_all[m]) for s, m in masks.items()}
    set_seed(0); t0 = time.time()
    mlp, mlp_info = train_model(MLP(len(FEATURES)), mlp_ds["train"], mlp_ds["validation"],
                                device, epochs=args.epochs)
    mlp_info["train_seconds"] = round(time.time() - t0, 1)

    # --- TCN on 72h windows ---
    ch = df[SEQ_CHANNELS].to_numpy(dtype=np.float32)
    ch_mu = np.nanmean(ch[masks["train"]], axis=0)
    ch_sd = np.nanstd(ch[masks["train"]], axis=0) + 1e-9
    ch = np.nan_to_num((ch - ch_mu) / ch_sd)
    positions = {s: np.flatnonzero(m) for s, m in masks.items()}
    positions = {s: p[p >= SEQ_LEN - 1] for s, p in positions.items()}
    tcn_ds = {s: SequenceData(ch, p, y_std_all[p]) for s, p in positions.items()}
    set_seed(0); t0 = time.time()
    tcn, tcn_info = train_model(TCN(len(SEQ_CHANNELS)), tcn_ds["train"], tcn_ds["validation"],
                                device, epochs=args.epochs)
    tcn_info["train_seconds"] = round(time.time() - t0, 1)

    results = {"_meta": {"device": device,
                         "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                         "torch_version": torch.__version__, "seed": 0,
                         "mlp_training": mlp_info, "tcn_training": tcn_info}}
    pred_frames = []
    for name, model, ds_map, pos_map in [
            ("mlp", mlp, mlp_ds, {s: np.flatnonzero(m) for s, m in masks.items()}),
            ("tcn", tcn, tcn_ds, positions)]:
        results[name] = {}
        for split in ("validation", "test"):
            pred = predict(model, ds_map[split], device) * y_std + y_mean
            results[name][split] = mae_rmse(y_all[pos_map[split]], pred)
            frame = df.iloc[pos_map[split]][["timestamp_berlin", TARGET]].copy()
            frame["model"], frame["split"], frame["pred"] = name, split, pred
            pred_frames.append(frame)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    pd.concat(pred_frames).to_csv(out / "predictions.csv.gz", compression="gzip", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

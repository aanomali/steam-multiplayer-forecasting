"""LSTM forecaster with raw sequence input + static game metadata.

Unlike the ML models, the LSTM does NOT consume the hand-engineered
lag/rolling features — it gets a 12-step window of raw dynamic
signals (log_avg, log_peak, peak/avg ratio, calendar) and learns its
own temporal representation.

Static metadata (F2P, price, genre flags, age) is concatenated to the
LSTM hidden state before the regression head.

Training: Adam, MSE on log-scale target, early stopping on val.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from common import (
    load_features, load_history, split_features,
    make_pred_frame, save_predictions, compute_metrics, TEST_START,
)

SEQ_LEN = 12
DYNAMIC_COLS = ["log_avg", "log_peak", "log_peak_avg_ratio", "month_sin", "month_cos"]
STATIC_COLS = [
    "is_free", "price_initial_usd",
    "is_coop", "is_pvp", "is_online_pvp", "is_online_coop",
    "has_mmo", "has_in_app_purchases", "is_cross_platform_mp",
    "log_age",
    "genre_action", "genre_indie", "genre_adventure", "genre_strategy",
    "genre_simulation", "genre_rpg", "genre_massively_multiplayer", "genre_casual",
]


def build_history_dynamic(history: pd.DataFrame) -> dict:
    """For each appid, return a DataFrame indexed by date with dynamic columns."""
    out = {}
    for appid, g in history.groupby("appid"):
        g = g.sort_values("date").set_index("date")
        d = pd.DataFrame(index=g.index)
        d["log_avg"]            = np.log1p(g["avg_players"])
        d["log_peak"]           = np.log1p(g["peak_players"])
        ratio = g["peak_players"] / g["avg_players"].clip(lower=1.0)
        d["log_peak_avg_ratio"] = np.log(ratio.clip(lower=1e-6))
        d["month_sin"]          = np.sin(2 * np.pi * d.index.month / 12)
        d["month_cos"]          = np.cos(2 * np.pi * d.index.month / 12)
        out[int(appid)] = d
    return out


def build_arrays(feats: pd.DataFrame, hist_dyn: dict, seq_len: int = SEQ_LEN):
    """Build (X_seq, X_static, y) arrays for the given feature rows."""
    X_seq, X_static, y, kept_idx = [], [], [], []
    drop_short = 0
    for idx, row in feats.iterrows():
        appid = int(row["appid"]); date = row["date"]
        h = hist_dyn.get(appid)
        if h is None or date not in h.index:
            drop_short += 1
            continue
        end_pos = h.index.get_loc(date)
        start_pos = end_pos - seq_len + 1
        if start_pos < 0:
            drop_short += 1
            continue
        seq = h.iloc[start_pos: end_pos + 1][DYNAMIC_COLS].to_numpy(dtype=np.float32)
        X_seq.append(seq)
        X_static.append(row[STATIC_COLS].to_numpy(dtype=np.float32))
        y.append(float(row["target_log_avg_next"]))
        kept_idx.append(idx)
    if drop_short:
        print(f"  build_arrays: dropped {drop_short} rows with insufficient history")
    return (
        np.stack(X_seq),
        np.stack(X_static),
        np.array(y, dtype=np.float32),
        np.array(kept_idx),
    )


class SeqDataset(Dataset):
    def __init__(self, X_seq, X_static, y):
        self.X_seq = torch.from_numpy(X_seq)
        self.X_static = torch.from_numpy(X_static)
        self.y = torch.from_numpy(y)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.X_seq[i], self.X_static[i], self.y[i]


class LSTMForecaster(nn.Module):
    def __init__(self, dyn_dim, static_dim, hidden=64, mlp_hidden=64, dropout=0.15):
        super().__init__()
        self.lstm = nn.LSTM(dyn_dim, hidden, batch_first=True, num_layers=1)
        self.static_mlp = nn.Sequential(
            nn.Linear(static_dim, 32), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + 32, mlp_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 1),
        )

    def forward(self, x_seq, x_static):
        _, (h_n, _) = self.lstm(x_seq)
        h = h_n.squeeze(0)
        s = self.static_mlp(x_static)
        return self.head(torch.cat([h, s], dim=-1)).squeeze(-1)


def train(model, loader, val_loader, epochs=40, lr=1e-3, patience=6, device="cpu"):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    loss_fn = nn.MSELoss()
    best_val, bad, best_state = float("inf"), 0, None
    for epoch in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for x_seq, x_static, y in loader:
            x_seq, x_static, y = x_seq.to(device), x_static.to(device), y.to(device)
            opt.zero_grad()
            pred = model(x_seq, x_static)
            loss = loss_fn(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item()) * len(y); n += len(y)
        train_mse = tot / n

        model.eval()
        val_tot, val_n = 0.0, 0
        with torch.no_grad():
            for x_seq, x_static, y in val_loader:
                x_seq, x_static, y = x_seq.to(device), x_static.to(device), y.to(device)
                pred = model(x_seq, x_static)
                val_tot += float(loss_fn(pred, y).item()) * len(y); val_n += len(y)
        val_mse = val_tot / val_n
        marker = ""
        if val_mse < best_val - 1e-5:
            best_val = val_mse; bad = 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            marker = "  *best"
        else:
            bad += 1
        print(f"  epoch {epoch + 1:>2}  train_mse={train_mse:.4f}  val_mse={val_mse:.4f}{marker}")
        if bad >= patience:
            print(f"  early stop at epoch {epoch + 1}")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict(model, loader, device="cpu"):
    model.eval()
    preds = []
    with torch.no_grad():
        for x_seq, x_static, _ in loader:
            x_seq, x_static = x_seq.to(device), x_static.to(device)
            preds.append(model(x_seq, x_static).cpu().numpy())
    return np.concatenate(preds)


def main():
    torch.manual_seed(42); np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    feats = load_features()
    history = load_history()
    train_df, val_df, test_df = split_features(feats)

    hist_dyn = build_history_dynamic(history)

    print("building train arrays...")
    Xs_tr, Xst_tr, y_tr, _ = build_arrays(train_df, hist_dyn)
    print(f"  shape: seq={Xs_tr.shape}, static={Xst_tr.shape}, y={y_tr.shape}")

    print("building val arrays...")
    Xs_va, Xst_va, y_va, _ = build_arrays(val_df, hist_dyn)

    print("building test arrays...")
    Xs_te, Xst_te, y_te, test_idx_kept = build_arrays(test_df, hist_dyn)

    # Standardize static features using training statistics
    st_mean = Xst_tr.mean(axis=0, keepdims=True)
    st_std = Xst_tr.std(axis=0, keepdims=True) + 1e-6
    Xst_tr = (Xst_tr - st_mean) / st_std
    Xst_va = (Xst_va - st_mean) / st_std
    Xst_te = (Xst_te - st_mean) / st_std

    # Sequence features: standardize only the first 3 numeric, leave sin/cos as is
    seq_mean = Xs_tr[:, :, :3].mean(axis=(0, 1), keepdims=True)
    seq_std = Xs_tr[:, :, :3].std(axis=(0, 1), keepdims=True) + 1e-6
    for arr in (Xs_tr, Xs_va, Xs_te):
        arr[:, :, :3] = (arr[:, :, :3] - seq_mean) / seq_std

    train_loader = DataLoader(SeqDataset(Xs_tr, Xst_tr, y_tr), batch_size=128, shuffle=True)
    val_loader   = DataLoader(SeqDataset(Xs_va, Xst_va, y_va), batch_size=256)
    test_loader  = DataLoader(SeqDataset(Xs_te, Xst_te, y_te), batch_size=256)

    model = LSTMForecaster(dyn_dim=len(DYNAMIC_COLS), static_dim=len(STATIC_COLS),
                           hidden=64, dropout=0.15).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params}")

    t0 = time.time()
    model = train(model, train_loader, val_loader, epochs=40, patience=6, device=device)
    print(f"trained in {time.time() - t0:.1f}s")

    yhat_log = predict(model, test_loader, device=device)
    test_kept = test_df.loc[test_idx_kept].copy()
    pf = make_pred_frame(test_kept, yhat_log, "lstm")
    path = save_predictions("lstm", pf)
    m = compute_metrics(pf, history=history, cutoff=TEST_START)
    print(f"\n[lstm] -> {path}")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts/models")
    main()

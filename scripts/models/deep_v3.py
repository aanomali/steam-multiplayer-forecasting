"""LSTM V3: predicts diff with sequence input + static features INCLUDING news.

Adds 4 news-derived features to the static side: news_count (current),
news_count_lag_1, news_roll_mean_6, log_news_cumulative.
"""

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import (
    load_history, split_features,
    make_pred_frame, save_predictions, compute_metrics, TEST_START,
)
from deep import (
    SEQ_LEN, DYNAMIC_COLS,
    build_history_dynamic, SeqDataset, LSTMForecaster, train, predict,
)

V3_FEATURES = "data/processed/features_v3.csv"

STATIC_COLS_V3 = [
    "is_free", "price_initial_usd",
    "is_coop", "is_pvp", "is_online_pvp", "is_online_coop",
    "has_mmo", "has_in_app_purchases", "is_cross_platform_mp",
    "log_age",
    "any_major_sale", "is_covid_era",
    "news_count", "news_count_lag_1", "news_roll_mean_6", "log_news_cumulative",
    "genre_action", "genre_indie", "genre_adventure", "genre_strategy",
    "genre_simulation", "genre_rpg", "genre_massively_multiplayer", "genre_casual",
]


def build_arrays_v3(feats: pd.DataFrame, hist_dyn: dict, seq_len: int = SEQ_LEN):
    X_seq, X_static, y, kept_idx = [], [], [], []
    drop_short = 0
    for idx, row in feats.iterrows():
        appid = int(row["appid"]); date = row["date"]
        h = hist_dyn.get(appid)
        if h is None or date not in h.index:
            drop_short += 1; continue
        end_pos = h.index.get_loc(date)
        start_pos = end_pos - seq_len + 1
        if start_pos < 0:
            drop_short += 1; continue
        seq = h.iloc[start_pos: end_pos + 1][DYNAMIC_COLS].to_numpy(dtype=np.float32)
        X_seq.append(seq)
        X_static.append(row[STATIC_COLS_V3].to_numpy(dtype=np.float32))
        y.append(float(row["target_diff_next"]))
        kept_idx.append(idx)
    if drop_short:
        print(f"  dropped {drop_short} rows with insufficient history")
    return (
        np.stack(X_seq),
        np.stack(X_static),
        np.array(y, dtype=np.float32),
        np.array(kept_idx),
    )


def main():
    torch.manual_seed(42); np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    feats = pd.read_csv(V3_FEATURES, parse_dates=["date"])
    history = load_history()
    train_df, val_df, test_df = split_features(feats)
    hist_dyn = build_history_dynamic(history)

    print("building train arrays...")
    Xs_tr, Xst_tr, y_tr, _ = build_arrays_v3(train_df, hist_dyn)
    print(f"  shape: seq={Xs_tr.shape}, static={Xst_tr.shape}")
    Xs_va, Xst_va, y_va, _ = build_arrays_v3(val_df, hist_dyn)
    Xs_te, Xst_te, y_te, test_idx_kept = build_arrays_v3(test_df, hist_dyn)

    st_mean = Xst_tr.mean(axis=0, keepdims=True)
    st_std  = Xst_tr.std(axis=0, keepdims=True) + 1e-6
    for arr in (Xst_tr, Xst_va, Xst_te):
        arr[:] = (arr - st_mean) / st_std
    seq_mean = Xs_tr[:, :, :3].mean(axis=(0, 1), keepdims=True)
    seq_std  = Xs_tr[:, :, :3].std(axis=(0, 1), keepdims=True) + 1e-6
    for arr in (Xs_tr, Xs_va, Xs_te):
        arr[:, :, :3] = (arr[:, :, :3] - seq_mean) / seq_std

    train_loader = DataLoader(SeqDataset(Xs_tr, Xst_tr, y_tr), batch_size=128, shuffle=True)
    val_loader   = DataLoader(SeqDataset(Xs_va, Xst_va, y_va), batch_size=256)
    test_loader  = DataLoader(SeqDataset(Xs_te, Xst_te, y_te), batch_size=256)

    model = LSTMForecaster(dyn_dim=len(DYNAMIC_COLS), static_dim=len(STATIC_COLS_V3),
                           hidden=64, dropout=0.15).to(device)
    print(f"model params: {sum(p.numel() for p in model.parameters())}")

    t0 = time.time()
    model = train(model, train_loader, val_loader, epochs=40, patience=6, device=device)
    print(f"trained in {time.time() - t0:.1f}s")

    diff_pred = predict(model, test_loader, device=device)
    test_kept = test_df.loc[test_idx_kept].copy()
    log_avg_t = test_kept["log_avg"].to_numpy(dtype=float)
    y_pred_log = log_avg_t + diff_pred

    pf = make_pred_frame(test_kept, y_pred_log, "lstm_v3")
    save_predictions("lstm_v3", pf)
    m = compute_metrics(pf, history=history, cutoff=TEST_START)
    print(f"\n[lstm_v3]")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts/models")
    main()

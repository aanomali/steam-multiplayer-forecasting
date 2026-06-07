"""LSTM V2: predicts diff (deviation from naive) instead of absolute log_avg.

Same architecture as deep.py but target reformulated.
"""

import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import (
    load_features, load_history, split_features,
    make_pred_frame, save_predictions, compute_metrics, TEST_START,
)
from deep import (
    SEQ_LEN, DYNAMIC_COLS, STATIC_COLS,
    build_history_dynamic, build_arrays,
    SeqDataset, LSTMForecaster, train, predict,
)


def main():
    torch.manual_seed(42); np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    feats = load_features()
    history = load_history()
    train_df, val_df, test_df = split_features(feats)

    hist_dyn = build_history_dynamic(history)

    print("building train arrays...")
    Xs_tr, Xst_tr, _, _ = build_arrays(train_df, hist_dyn)
    y_tr = train_df["target_diff_next"].to_numpy(dtype=np.float32)
    y_tr = y_tr[-len(Xs_tr):] if len(y_tr) > len(Xs_tr) else y_tr
    Xs_va, Xst_va, _, _ = build_arrays(val_df, hist_dyn)
    y_va = val_df["target_diff_next"].to_numpy(dtype=np.float32)
    y_va = y_va[-len(Xs_va):] if len(y_va) > len(Xs_va) else y_va
    Xs_te, Xst_te, _, test_idx_kept = build_arrays(test_df, hist_dyn)
    y_te = test_df.loc[test_idx_kept, "target_diff_next"].to_numpy(dtype=np.float32)

    print(f"  shape: seq={Xs_tr.shape}, static={Xst_tr.shape}, y={y_tr.shape}")
    print(f"  diff target mean={y_tr.mean():.4f}, std={y_tr.std():.4f}")

    st_mean = Xst_tr.mean(axis=0, keepdims=True)
    st_std  = Xst_tr.std(axis=0, keepdims=True) + 1e-6
    Xst_tr = (Xst_tr - st_mean) / st_std
    Xst_va = (Xst_va - st_mean) / st_std
    Xst_te = (Xst_te - st_mean) / st_std

    seq_mean = Xs_tr[:, :, :3].mean(axis=(0, 1), keepdims=True)
    seq_std  = Xs_tr[:, :, :3].std(axis=(0, 1), keepdims=True) + 1e-6
    for arr in (Xs_tr, Xs_va, Xs_te):
        arr[:, :, :3] = (arr[:, :, :3] - seq_mean) / seq_std

    train_loader = DataLoader(SeqDataset(Xs_tr, Xst_tr, y_tr), batch_size=128, shuffle=True)
    val_loader   = DataLoader(SeqDataset(Xs_va, Xst_va, y_va), batch_size=256)
    test_loader  = DataLoader(SeqDataset(Xs_te, Xst_te, y_te), batch_size=256)

    model = LSTMForecaster(dyn_dim=len(DYNAMIC_COLS), static_dim=len(STATIC_COLS),
                           hidden=64, dropout=0.15).to(device)
    print(f"model params: {sum(p.numel() for p in model.parameters())}")

    t0 = time.time()
    model = train(model, train_loader, val_loader, epochs=40, patience=6, device=device)
    print(f"trained in {time.time() - t0:.1f}s")

    diff_pred = predict(model, test_loader, device=device)
    test_kept = test_df.loc[test_idx_kept].copy()
    log_avg_t = test_kept["log_avg"].to_numpy(dtype=float)
    y_pred_log = log_avg_t + diff_pred

    pf = make_pred_frame(test_kept, y_pred_log, "lstm_v2")
    path = save_predictions("lstm_v2", pf)
    m = compute_metrics(pf, history=history, cutoff=TEST_START)
    print(f"\n[lstm_v2] -> {path}")
    print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
    print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts/models")
    main()

"""V3 ensemble: blend xgboost_v3 + lstm_v3, also a shrunk variant."""

import sys
import pandas as pd

from common import load_history, save_predictions, compute_metrics, TEST_START, PRED_DIR
from ensemble import load, blend


def main():
    history = load_history()
    xgb_v3  = load("xgboost_v3")
    lstm_v3 = load("lstm_v3")
    naive   = load("naive")

    for name, parts, weights in [
        ("ensemble_v3",        [xgb_v3, lstm_v3],        None),
        ("ensemble_v3_shrink", [xgb_v3, lstm_v3, naive], None),
        ("ensemble_v3_xgb_heavy", [xgb_v3, lstm_v3, naive], [0.55, 0.25, 0.20]),
    ]:
        pf = blend(*parts, weights=weights, model_name=name)
        save_predictions(name, pf)
        m = compute_metrics(pf, history=history, cutoff=TEST_START)
        print(f"\n[{name}]")
        print(f"  MAE={m['MAE']:>11,.0f}  RMSE={m['RMSE']:>11,.0f}  MAPE={m['MAPE']:.1f}%  sMAPE={m['sMAPE']:.1f}%")
        print(f"  MAE_log={m['MAE_log']:.4f}  R2_log={m['R2_log']:.4f}  DirAcc={m['DirAcc']:.1f}%  MASE={m['MASE']:.3f}")


if __name__ == "__main__":
    sys.path.insert(0, "scripts/models")
    main()

"""
HAR-RV v2 — rolling-window refit, compared against v1 (static).

For each day in the test period, the model is refit on the trailing
config["rolling_window"] trading days before that day, a prediction is
made, then the window slides one day forward and the process repeats.
This is a walk-forward, no-look-ahead procedure.

Edit CONFIG below to point at a different data file or adjust any parameter.

Save results to CSV:
    python har_rolling.py --save-csv
    python har_rolling.py --save-csv my_results.csv
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from har_utils import (
    DEFAULT_CONFIG,
    load_data,
    compute_rv,
    build_har_features,
    _check_no_lookahead,
    split_har_data,
    fit_har_ols,
    rolling_window_predict,
    eval_split,
    print_split_summary,
    print_metrics_table,
)

CONFIG = {**DEFAULT_CONFIG}   # override any key here to adapt to a new dataset

_DEFAULT_CSV = "har_rolling_results.csv"


def _sig_stars(p: float) -> str:
    import math
    if math.isnan(p): return "n/a"
    if p < 0.001:     return "***"
    if p < 0.01:      return "**"
    if p < 0.05:      return "*"
    return ""


def build_results_df(static_fit, rolling_m: dict, config: dict) -> pd.DataFrame:
    """Return a DataFrame comparing static and rolling performance per split."""
    rows = []
    for split, m in static_fit.diagnostics["split_metrics"].items():
        row = {
            "model":        "Static HAR",
            "split":        split,
            "rv_estimator": config.get("rv_method", "garman_klass"),
            **m,
        }
        for coef in ("const", "RV_d", "RV_w", "RV_m"):
            p = static_fit.params.get(coef, {})
            row[f"beta_{coef}"]     = p.get("mean",   float("nan"))
            row[f"beta_{coef}_sig"] = _sig_stars(p.get("pvalue", float("nan")))
        rows.append(row)
    rows.append({
        "model":   f"Rolling HAR (w={config['rolling_window']})",
        "split":   "test",
        "rv_estimator": config.get("rv_method", "garman_klass"),
        **rolling_m,
        **{f"beta_{c}": float("nan") for c in ("const", "RV_d", "RV_w", "RV_m")},
        **{f"beta_{c}_sig": "n/a"   for c in ("const", "RV_d", "RV_w", "RV_m")},
    })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_comparison(splits, static_fit, rolling_preds, config):
    """Single panel: actual vs. static vs. rolling over the test period."""
    test_index  = splits["test"].index
    vol_actual  = np.sqrt(np.clip(splits["test"]["RV"].values, 0, None))
    mask_test   = static_fit.split_labels == "test"
    vol_static  = np.sqrt(np.clip(static_fit.rv_fitted[mask_test], 0, None))
    vol_rolling = np.sqrt(np.clip(rolling_preds.reindex(test_index).values, 0, None))

    window = config["rolling_window"]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(test_index, vol_actual,  color="grey", lw=1.0, alpha=0.8, label="actual")
    ax.plot(test_index, vol_static,  color="C1",   lw=1.0, label="static HAR (fixed train coef.)")
    ax.plot(test_index, vol_rolling, color="C3",   lw=1.0, label=f"rolling HAR (w={window})")
    ax.set(title="Test period: static vs rolling-window HAR",
           ylabel="vol (%, √RV)", xlabel="date")
    ax.legend()
    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HAR-RV v2 — rolling-window refit vs. static",
        epilog=(f"  python har_rolling.py --save-csv          # save to {_DEFAULT_CSV}\n"
                f"  python har_rolling.py --save-csv my.csv"),
    )
    parser.add_argument("--save-csv", nargs="?", const=_DEFAULT_CSV, metavar="PATH",
                        help=f"Export metrics + coefficients to CSV (default: {_DEFAULT_CSV})")
    args = parser.parse_args()

    df     = load_data(CONFIG)
    rv     = compute_rv(df, CONFIG)
    df_har = build_har_features(rv)
    _check_no_lookahead(rv, df_har)

    splits = split_har_data(df_har, CONFIG)
    print_split_summary(splits, df_har)

    static_fit, _ = fit_har_ols(splits, CONFIG)

    window = CONFIG["rolling_window"]
    print(f"\nRolling refit: window={window} days across {len(splits['test'])} test days...")
    rolling_preds = rolling_window_predict(df_har, splits["test"].index, CONFIG)
    print(f"done ({len(rolling_preds)} refits)")

    test_y    = splits["test"].loc[rolling_preds.index, "RV"].values
    rolling_m = eval_split(test_y, rolling_preds.values)

    rows = []
    for label, m in static_fit.diagnostics["split_metrics"].items():
        rows.append({"model": "Static (fixed train coef.)", "split": label,
                     **m, "oos": label != "train"})
    rows.append({"model": f"Rolling (refit, w={window})", "split": "test",
                 **rolling_m, "oos": True})
    print_metrics_table(rows, header="--- Model comparison (metrics in percent² units) ---")

    if args.save_csv:
        df_out = build_results_df(static_fit, rolling_m, CONFIG)
        df_out.to_csv(args.save_csv, index=False)
        print(f"\nSaved: {args.save_csv}")
    else:
        print(f"\nTip: python har_rolling.py --save-csv  to export results to CSV.")

    plot_comparison(splits, static_fit, rolling_preds, CONFIG)

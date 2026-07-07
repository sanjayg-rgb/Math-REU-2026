"""
HAR variants practice run — Russell 2000.

Compares all six model/estimation combinations side-by-side on the same
70/10/20 chronological split so results are directly comparable:

  Static models (coefficients fit once on train, held fixed for test):
    [1] Standard HAR  — raw RV on lagged RV_d, RV_w, RV_m
    [2] Log-HAR       — log(RV) on lagged log averages; predictions back-transformed
    [3] LevHAR        — raw RV + lagged negative-return leverage term

  Rolling models (refit daily on trailing CONFIG["rolling_window"] days):
    [4] Rolling Standard HAR
    [5] Rolling Log-HAR
    [6] Rolling LevHAR

All metrics are reported on the raw RV scale (percent²) for cross-model
comparison. Log-HAR's in-model log-scale R² is also printed separately.

Edit CONFIG to point at a different file.
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from har_utils import (
    DEFAULT_CONFIG,
    load_data, compute_rv,
    build_har_features, build_log_har_features, build_levhar_features,
    _check_no_lookahead,
    split_har_data,
    fit_har_ols, fit_log_har_ols, fit_levhar_ols,
    rolling_window_predict,
    eval_split,
    print_split_summary, print_metrics_table,
    plot_har_fit,
    _SPLIT_COLORS,
)

CONFIG = {**DEFAULT_CONFIG}

_DEFAULT_CSV = "har_variants_results.csv"


def _sig_stars(p: float) -> str:
    if np.isnan(p): return "n/a"
    if p < 0.001:   return "***"
    if p < 0.01:    return "**"
    if p < 0.05:    return "*"
    return ""


def build_results_df(fits_static, rolling_metrics, config: dict) -> pd.DataFrame:
    """Return a flat DataFrame with metrics and coefficients for all 6 model variants."""
    labels  = ["Standard HAR", "Log-HAR", "LevHAR"]
    roll_lbl = ["Rolling Standard HAR", "Rolling Log-HAR", "Rolling LevHAR"]
    rv_est  = config.get("rv_method", "garman_klass")

    rows = []
    for label, fit in zip(labels, fits_static):
        for split, m in fit.diagnostics["split_metrics"].items():
            row = {"model": label, "split": split, "rv_estimator": rv_est, **m}
            for coef, vals in fit.params.items():
                row[f"beta_{coef}"]     = vals.get("mean",   float("nan"))
                row[f"beta_{coef}_sig"] = _sig_stars(vals.get("pvalue", float("nan")))
            rows.append(row)

    for label, m in zip(roll_lbl, rolling_metrics):
        row = {"model": label, "split": "test", "rv_estimator": rv_est, **m}
        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Comparison plot — test period only, all models on one canvas
# ---------------------------------------------------------------------------

def plot_test_comparison(splits_har, fits_static, rolling_preds, config):
    """
    Two rows × three columns: each column is one model variant,
    top row = static, bottom row = rolling. All in √RV space.
    """
    test_idx     = splits_har["test"].index
    vol_actual   = np.sqrt(np.clip(splits_har["test"]["RV"].values, 0, None))
    model_labels = ["Standard HAR", "Log-HAR", "LevHAR"]
    colors_static  = ["C1", "C4", "C5"]
    colors_rolling = ["C3", "C6", "C8"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 8), sharey=False)
    fig.suptitle("Russell 2000 — test period (all 6 variants)", fontsize=13)

    for col, (label, fit, roll_preds, cs, cr) in enumerate(
        zip(model_labels, fits_static, rolling_preds, colors_static, colors_rolling)
    ):
        mask_t  = fit.split_labels == "test"
        vol_fit = np.sqrt(np.clip(fit.rv_fitted[mask_t], 0, None))
        vol_rol = np.sqrt(np.clip(roll_preds.reindex(test_idx).values, 0, None))

        for row, (vol_pred, color, kind) in enumerate([
            (vol_fit, cs, "Static"),
            (vol_rol, cr, f"Rolling (w={config['rolling_window']})"),
        ]):
            ax = axes[row][col]
            ax.plot(test_idx, vol_actual, color="grey", lw=0.7, alpha=0.6, label="actual")
            ax.plot(test_idx, vol_pred, color=color, lw=0.8, label=kind)
            ax.set_title(f"{label} — {kind}", fontsize=9)
            ax.set_xlabel("date", fontsize=8)
            ax.set_ylabel("vol (%, √RV)", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.legend(fontsize=7)

    fig.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HAR variants — Standard / Log-HAR / LevHAR, static + rolling",
        epilog=(f"  python har_variants.py --save-csv          # save to {_DEFAULT_CSV}\n"
                f"  python har_variants.py --save-csv my.csv"),
    )
    parser.add_argument("--save-csv", nargs="?", const=_DEFAULT_CSV, metavar="PATH",
                        help=f"Export metrics + coefficients to CSV (default: {_DEFAULT_CSV})")
    args = parser.parse_args()

    # ── load data ──────────────────────────────────────────────────────────
    df  = load_data(CONFIG)
    rv  = compute_rv(df, CONFIG)

    # ── build all three feature sets ───────────────────────────────────────
    df_har    = build_har_features(rv)
    df_loghar = build_log_har_features(rv)
    df_levhar = build_levhar_features(rv, df["Close"])

    _check_no_lookahead(rv, df_har)

    # ── chronological splits (same 70/10/20 boundaries for all) ───────────
    splits_har    = split_har_data(df_har,    CONFIG)
    splits_loghar = split_har_data(df_loghar, CONFIG)
    splits_levhar = split_har_data(df_levhar, CONFIG)
    print_split_summary(splits_har, df_har)

    # ── static fits ────────────────────────────────────────────────────────
    print("\nFitting static models...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_std, r_std = fit_har_ols(splits_har,    CONFIG)
        fit_log, r_log = fit_log_har_ols(splits_loghar, CONFIG)
        fit_lev, r_lev = fit_levhar_ols(splits_levhar, CONFIG)

    # ── rolling predictions ─────────────────────────────────────────────
    test_idx = splits_har["test"].index

    print(f"\nRolling refits (window={CONFIG['rolling_window']}, {len(test_idx)} test days each)...")
    roll_std = rolling_window_predict(
        df_har, test_idx, CONFIG)
    print("  standard done")

    roll_log = rolling_window_predict(
        df_loghar, test_idx, CONFIG,
        target_col="log_RV",
        feature_cols=["log_RV_d", "log_RV_w", "log_RV_m"],
        back_transform=np.exp)
    print("  log-HAR done")

    roll_lev = rolling_window_predict(
        df_levhar, test_idx, CONFIG,
        target_col="RV",
        feature_cols=["RV_d", "RV_w", "RV_m", "lev_d"])
    print("  LevHAR done")

    # ── compute rolling metrics ───────────────────────────────────────────
    def rolling_metrics(splits_src, preds):
        y = splits_src["test"].loc[preds.index, "RV"].values
        return eval_split(y, preds.values)

    roll_std_m = rolling_metrics(splits_har,    roll_std)
    roll_log_m = rolling_metrics(splits_loghar, roll_log)
    roll_lev_m = rolling_metrics(splits_levhar, roll_lev)

    # ── summary table (raw-RV scale throughout) ───────────────────────────
    rows = []
    for label, fit in [("Standard HAR", fit_std), ("Log-HAR (raw scale)", fit_log),
                        ("LevHAR",       fit_lev)]:
        for split in ("train", "val", "test"):
            m = fit.diagnostics["split_metrics"][split]
            rows.append({"model": label, "split": split, **m, "oos": split != "train"})

    for label, m in [("Rolling Standard HAR", roll_std_m),
                     ("Rolling Log-HAR",       roll_log_m),
                     ("Rolling LevHAR",        roll_lev_m)]:
        rows.append({"model": label, "split": "test", **m, "oos": True})

    print_metrics_table(rows, header="--- All 6 variants (metrics in percent² units) ---")

    # ── log-scale R² for Log-HAR (in-model fit quality) ──────────────────
    log_m = fit_log.diagnostics.get("log_split_metrics", {})
    if log_m:
        print("\nLog-HAR in-model (log-scale) R²:")
        for split, m in log_m.items():
            print(f"  {split:8s}: R²={m['r2']:.4f}  RMSE={m['rmse']:.4f}")

    # ── coefficient summary ───────────────────────────────────────────────
    print("\nLevHAR leverage coefficient (lev_d):")
    lev_p = fit_lev.params.get("lev_d", {})
    print(f"  β_lev = {lev_p.get('mean', float('nan')):.4f}  "
          f"SE={lev_p.get('sd', float('nan')):.4f}  "
          f"p={lev_p.get('pvalue', float('nan')):.4f}  "
          f"(expected sign: negative)")

    # ── optional CSV save ─────────────────────────────────────────────────
    if args.save_csv:
        df_out = build_results_df(
            [fit_std, fit_log, fit_lev],
            [roll_std_m, roll_log_m, roll_lev_m],
            CONFIG,
        )
        df_out.to_csv(args.save_csv, index=False)
        print(f"\nSaved: {args.save_csv}")
    else:
        print(f"\nTip: python har_variants.py --save-csv  to export results to CSV.")

    # ── plots ─────────────────────────────────────────────────────────────
    plot_har_fit(fit_std, title_prefix="Russell 2000")
    plot_har_fit(fit_log, title_prefix="Russell 2000")
    plot_har_fit(fit_lev, title_prefix="Russell 2000")
    plot_test_comparison(
        splits_har,
        [fit_std, fit_log, fit_lev],
        [roll_std, roll_log, roll_lev],
        CONFIG,
    )

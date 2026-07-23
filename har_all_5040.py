"""
Unified multi-equity runner — all models, per-equity prediction CSVs.
50 / 10 / 40 chronological train / val / test split variant.

For every equity this script runs all 8 model families and writes:
    results_5040/{equity}/predictions.csv   — one row per test day, all predictions
    results_5040/all_metrics.xlsx           — cross-equity summary (optional)

Prediction CSV columns:
    date, actual_RV,
    static_HAR_pred,    roll_HAR_pred,
    static_logHAR_pred, roll_logHAR_pred,
    static_levHAR_pred, roll_levHAR_pred,
    ridge_pred,         roll_ridge_pred,
    lasso_pred,         roll_lasso_pred,
    rf_pred,
    nn_pred,
    gb_pred

Rolling is computed for OLS models (252-day window) and Ridge/Lasso
(~0.001s/window with fixed CV alpha). Rolling RF/NN/GB are excluded —
each takes ~0.05s/window × 1300 windows × 42 equities ≈ hours.

Usage:
    python har_all_5040.py
    python har_all_5040.py --save-xlsx
    python har_all_5040.py --save-xlsx /path/to/metrics.xlsx
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso

from har_utils import (
    DEFAULT_CONFIG,
    load_data, compute_rv,
    build_har_features, build_log_har_features, build_levhar_features,
    _check_no_lookahead,
    split_har_data,
    fit_har_ols, fit_log_har_ols, fit_levhar_ols,
    fit_ridge_har, fit_lasso_har,
    fit_rf_har, fit_nn_har, fit_gb_har,
    rolling_window_predict, rolling_ml_predict,
    eval_split,
    HARFit,
)

CONFIG: Dict[str, Any] = {
    **DEFAULT_CONFIG,
    "data_path":          "/Users/sanjaygopalakrishnan/Downloads/Equities Index Catalogue –  26 years.xlsx",
    "skip_sheets":        ["Table of Contents"],
    "min_rows":           500,
    "out_dir":            "./results_5040",
    # OLS rolling uses a longer window than ML models for coefficient stability.
    # 252 days ensures RV_m has enough variation to be identified correctly.
    "rolling_window_ols": 252,
    # 50 / 10 / 40 split (overrides DEFAULT_CONFIG 70/10/20)
    "train_frac":         0.50,
    "val_frac":           0.10,
}

_DEFAULT_XLSX = "./results_5040/all_metrics.xlsx"


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def build_registry(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    xl   = pd.ExcelFile(config["data_path"])
    skip = set(config.get("skip_sheets", []))
    registry: Dict[str, Dict[str, Any]] = {}
    for sheet in xl.sheet_names:
        if sheet in skip:
            continue
        raw = pd.read_excel(xl, sheet_name=sheet, header=None)
        date_col, hdr_row = None, None
        for i in range(min(50, len(raw))):
            val = str(raw.iloc[i, 0]).strip()
            if val in ("Exchange Date", "Date"):
                date_col, hdr_row = val, i
                break
        if date_col is None:
            continue
        cols     = [str(c).strip() for c in raw.iloc[hdr_row]]
        has_ohlc = all(c in cols for c in ("Open", "High", "Low", "Close"))
        if "Close" not in cols:
            continue
        registry[sheet] = {
            "sheet_name": sheet,
            "date_col":   date_col,
            "price_cols": ["Open", "High", "Low", "Close"] if has_ohlc else ["Close"],
            "rv_method":  "garman_klass" if has_ohlc else "squared_returns",
        }
    return registry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe(name: str) -> str:
    return re.sub(r"[^\w]", "_", name)[:60]


def _test_preds(fit: HARFit) -> pd.Series:
    """Extract test-period fitted values as a date-indexed Series."""
    mask = fit.split_labels == "test"
    return pd.Series(fit.rv_fitted[mask], index=fit.index[mask])


def _r2_str(m: dict) -> str:
    return f"R2={m.get('r2', float('nan')):.3f}"


# ---------------------------------------------------------------------------
# Per-equity pipeline
# ---------------------------------------------------------------------------

def run_equity(
    name: str,
    equity_meta: Dict[str, Any],
    config: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    per_cfg  = {**config, **equity_meta}
    ols_cfg  = {**per_cfg, "rolling_window": config.get("rolling_window_ols", 252)}

    try:
        df = load_data(per_cfg)
    except Exception as exc:
        print(f"  ERROR loading: {exc}")
        return None

    if len(df) < config["min_rows"]:
        print(f"  SKIP -- only {len(df)} rows")
        return None

    rv    = compute_rv(df, per_cfg)
    close = df["Close"]

    df_har = build_har_features(rv)
    if len(df_har) < config["min_rows"]:
        print(f"  SKIP -- only {len(df_har)} usable rows")
        return None

    _check_no_lookahead(rv, df_har, n_checks=3)
    splits   = split_har_data(df_har, per_cfg)
    test_idx = splits["test"].index
    n        = {k: len(v) for k, v in splits.items()}
    print(f"  rows={len(df_har)}  train={n['train']}  val={n['val']}  "
          f"test={n['test']}  rv={equity_meta['rv_method']}")

    preds   = pd.DataFrame({"actual_RV": splits["test"]["RV"]}, index=test_idx)
    metrics: Dict[str, Any] = {}

    # ── Standard HAR OLS ─────────────────────────────────────────────────────
    print("  [HAR]        static...", end=" ", flush=True)
    fit_std, _ = fit_har_ols(splits, per_cfg)
    preds["static_HAR_pred"] = _test_preds(fit_std)
    metrics["HAR_static"] = fit_std.diagnostics["split_metrics"]["test"]
    print(_r2_str(metrics["HAR_static"]), end="  rolling...", flush=True)

    roll_har = rolling_window_predict(df_har, test_idx, ols_cfg)
    preds["roll_HAR_pred"] = roll_har.reindex(test_idx)
    y_r = splits["test"].loc[roll_har.index, "RV"].values
    metrics["HAR_rolling"] = eval_split(y_r, roll_har.values)
    print(_r2_str(metrics["HAR_rolling"]))

    # ── Log-HAR OLS ──────────────────────────────────────────────────────────
    df_log     = build_log_har_features(rv)
    splits_log = split_har_data(df_log, per_cfg)
    test_idx_l = splits_log["test"].index

    print("  [LogHAR]     static...", end=" ", flush=True)
    fit_log, _ = fit_log_har_ols(splits_log, per_cfg)
    preds["static_logHAR_pred"] = _test_preds(fit_log).reindex(test_idx)
    metrics["logHAR_static"] = fit_log.diagnostics["split_metrics"]["test"]
    print(_r2_str(metrics["logHAR_static"]), end="  rolling...", flush=True)

    roll_log = rolling_window_predict(
        df_log, test_idx_l, ols_cfg,
        target_col="log_RV",
        feature_cols=["log_RV_d", "log_RV_w", "log_RV_m"],
        back_transform=np.exp,
    )
    preds["roll_logHAR_pred"] = roll_log.reindex(test_idx)
    y_r = splits_log["test"].loc[roll_log.index, "RV"].values
    metrics["logHAR_rolling"] = eval_split(y_r, roll_log.values)
    print(_r2_str(metrics["logHAR_rolling"]))

    # ── LevHAR OLS ───────────────────────────────────────────────────────────
    df_lev     = build_levhar_features(rv, close)
    splits_lev = split_har_data(df_lev, per_cfg)
    test_idx_v = splits_lev["test"].index

    print("  [LevHAR]     static...", end=" ", flush=True)
    fit_lev, _ = fit_levhar_ols(splits_lev, per_cfg)
    preds["static_levHAR_pred"] = _test_preds(fit_lev).reindex(test_idx)
    metrics["levHAR_static"] = fit_lev.diagnostics["split_metrics"]["test"]
    print(_r2_str(metrics["levHAR_static"]), end="  rolling...", flush=True)

    roll_lev = rolling_window_predict(
        df_lev, test_idx_v, ols_cfg,
        target_col="RV",
        feature_cols=["RV_d", "RV_w", "RV_m", "lev_d"],
    )
    preds["roll_levHAR_pred"] = roll_lev.reindex(test_idx)
    y_r = splits_lev["test"].loc[roll_lev.index, "RV"].values
    metrics["levHAR_rolling"] = eval_split(y_r, roll_lev.values)
    print(_r2_str(metrics["levHAR_rolling"]))

    # ── Ridge ─────────────────────────────────────────────────────────────────
    print("  [Ridge]      static...", end=" ", flush=True)
    fit_ridge, _ = fit_ridge_har(splits, per_cfg)
    preds["ridge_pred"] = _test_preds(fit_ridge)
    alpha_r = fit_ridge.diagnostics["alpha"]
    metrics["ridge_static"] = fit_ridge.diagnostics["split_metrics"]["test"]
    print(_r2_str(metrics["ridge_static"]), end=f"  rolling (α={alpha_r:.4g})...", flush=True)

    roll_ridge = rolling_ml_predict(df_har, test_idx, per_cfg, Ridge, alpha=alpha_r)
    preds["roll_ridge_pred"] = roll_ridge.reindex(test_idx)
    y_r = splits["test"].loc[roll_ridge.index, "RV"].values
    metrics["ridge_rolling"] = eval_split(y_r, roll_ridge.values)
    print(_r2_str(metrics["ridge_rolling"]))

    # ── Lasso ─────────────────────────────────────────────────────────────────
    print("  [Lasso]      static...", end=" ", flush=True)
    fit_lasso, _ = fit_lasso_har(splits, per_cfg)
    preds["lasso_pred"] = _test_preds(fit_lasso)
    alpha_l  = fit_lasso.diagnostics["alpha"]
    n_nonz   = fit_lasso.diagnostics["n_nonzero"]
    metrics["lasso_static"] = fit_lasso.diagnostics["split_metrics"]["test"]
    print(_r2_str(metrics["lasso_static"]),
          end=f"  rolling (α={alpha_l:.4g}, nz={n_nonz})...", flush=True)

    roll_lasso = rolling_ml_predict(df_har, test_idx, per_cfg, Lasso, alpha=alpha_l)
    preds["roll_lasso_pred"] = roll_lasso.reindex(test_idx)
    y_r = splits["test"].loc[roll_lasso.index, "RV"].values
    metrics["lasso_rolling"] = eval_split(y_r, roll_lasso.values)
    print(_r2_str(metrics["lasso_rolling"]))

    # ── Random Forest (static only) ───────────────────────────────────────────
    print("  [RF]         static...", end=" ", flush=True)
    fit_rf, _ = fit_rf_har(splits, per_cfg)
    preds["rf_pred"] = _test_preds(fit_rf)
    metrics["rf_static"] = fit_rf.diagnostics["split_metrics"]["test"]
    print(_r2_str(metrics["rf_static"]))

    # ── Neural Network (static only) ──────────────────────────────────────────
    print("  [NN]         static...", end=" ", flush=True)
    fit_nn, _ = fit_nn_har(splits, per_cfg)
    preds["nn_pred"] = _test_preds(fit_nn)
    metrics["nn_static"] = fit_nn.diagnostics["split_metrics"]["test"]
    print(_r2_str(metrics["nn_static"]))

    # ── Gradient Boosting (static only) ───────────────────────────────────────
    print("  [GB]         static...", end=" ", flush=True)
    fit_gb, _ = fit_gb_har(splits, per_cfg)
    preds["gb_pred"] = _test_preds(fit_gb)
    metrics["gb_static"] = fit_gb.diagnostics["split_metrics"]["test"]
    print(_r2_str(metrics["gb_static"]))

    return {
        "name":      name,
        "rv_method": equity_meta["rv_method"],
        "preds":     preds,
        "metrics":   metrics,
    }


# ---------------------------------------------------------------------------
# Metrics summary
# ---------------------------------------------------------------------------

_MODEL_KEYS = [
    "HAR_static",    "HAR_rolling",
    "logHAR_static", "logHAR_rolling",
    "levHAR_static", "levHAR_rolling",
    "ridge_static",  "ridge_rolling",
    "lasso_static",  "lasso_rolling",
    "rf_static",
    "nn_static",
    "gb_static",
]


def build_metrics_df(results: Dict) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        m   = res["metrics"]
        row: Dict[str, Any] = {
            "equity":       name,
            "rv_estimator": "Garman-Klass" if res["rv_method"] == "garman_klass"
                            else "Squared Returns",
        }
        for key in _MODEL_KEYS:
            for metric in ("r2", "rmse", "mae"):
                row[f"{key}_{metric}"] = m.get(key, {}).get(metric, float("nan"))
        rows.append(row)
    return pd.DataFrame(rows).set_index("equity")


def print_summary(results: Dict) -> None:
    df = build_metrics_df(results)
    label_map = {
        "HAR_static_r2":     "HAR static   ",
        "HAR_rolling_r2":    "HAR rolling  ",
        "logHAR_static_r2":  "LogHAR static",
        "logHAR_rolling_r2": "LogHAR roll  ",
        "levHAR_static_r2":  "LevHAR static",
        "levHAR_rolling_r2": "LevHAR roll  ",
        "ridge_static_r2":   "Ridge static ",
        "ridge_rolling_r2":  "Ridge rolling",
        "lasso_static_r2":   "Lasso static ",
        "lasso_rolling_r2":  "Lasso rolling",
        "rf_static_r2":      "RF static    ",
        "nn_static_r2":      "NN static    ",
        "gb_static_r2":      "GB static    ",
    }
    print(f"\n{'='*62}")
    print("  Cross-equity test R² medians (all equities):")
    print(f"{'='*62}")
    for col, label in label_map.items():
        s = df[col].dropna()
        if len(s) == 0:
            continue
        print(f"  {label}: median={s.median():7.4f}  "
              f"range [{s.min():.3f}, {s.max():.3f}]  n={len(s)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Unified HAR platform — all models, per-equity prediction CSVs (50/10/40 split)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python har_all_5040.py\n"
            "  python har_all_5040.py --save-xlsx\n"
            "  python har_all_5040.py --save-xlsx /path/to/metrics.xlsx\n\n"
            "Output per equity: results_5040/{equity}/predictions.csv\n"
            "Rolling included: HAR/LogHAR/LevHAR (252-day OLS), Ridge, Lasso\n"
            "Rolling excluded: RF, NN, GB (each ~0.05s/window — hours for 42 equities)\n"
        ),
    )
    parser.add_argument("--save-xlsx", nargs="?", const=_DEFAULT_XLSX, metavar="PATH",
                        help=f"Save combined metrics to Excel (default: {_DEFAULT_XLSX})")
    args = parser.parse_args()

    out_root = Path(CONFIG["out_dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    print("Building equity registry...")
    registry = build_registry(CONFIG)
    print(f"Found {len(registry)} equities.\n")

    results: Dict[str, Any] = {}
    for i, (name, meta) in enumerate(registry.items(), 1):
        print(f"[{i:02d}/{len(registry)}] {name}")
        res = run_equity(name, meta, CONFIG)
        if res is None:
            continue
        results[name] = res

        eq_dir = out_root / _safe(name)
        eq_dir.mkdir(parents=True, exist_ok=True)
        pred_path = eq_dir / "predictions.csv"
        res["preds"].index.name = "date"
        res["preds"].reset_index().to_csv(pred_path, index=False)
        print(f"  → {pred_path}")

    if not results:
        print("No equities processed.")
    else:
        print_summary(results)

        if args.save_xlsx:
            xlsx_path = args.save_xlsx
            build_metrics_df(results).to_excel(xlsx_path, index=True)
            print(f"\nSaved metrics: {xlsx_path}")
        else:
            print(f"\nTip: python har_all_5040.py --save-xlsx  to export metrics to Excel.")

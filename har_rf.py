"""
Multi-equity Random Forest volatility platform — HAR-RF.

Auto-discovers every index sheet in the Excel file on each run.
Add or remove sheets in Excel, re-run, and the equity count updates automatically.

Features: RV_d, RV_w, RV_m (same HAR lags used across all models for comparability).
RF is scale-invariant — no StandardScaler needed.

Static fit:   300 trees, min_samples_leaf=5, no depth limit
Rolling fit:  100 trees per window  (~0.05s/window -> ~35 min for 42 equities)

Diagnostics show feature importances (mean decrease in impurity, sums to 1)
instead of linear coefficients — tells you which lag the forest relies on most.

Usage:
    python har_rf.py              # run all equities, print report
    python har_rf.py --save-xlsx  # also export metrics to Excel

For OLS / Ridge / Lasso / Log-HAR see har_ml.py.
For Neural Network see har_nn.py.
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from har_utils import (
    DEFAULT_CONFIG,
    load_data, compute_rv,
    build_har_features,
    _check_no_lookahead,
    split_har_data,
    fit_rf_har, rolling_rf_predict,
    eval_split,
    HARFit,
    _SPLIT_COLORS, _SPLIT_NAMES,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIG: Dict[str, Any] = {
    **DEFAULT_CONFIG,
    "data_path":   "/Users/sanjaygopalakrishnan/Downloads/Equities Index Catalogue –  26 years.xlsx",
    "skip_sheets": ["Table of Contents"],
    "min_rows":    500,
    "out_dir":     "./har_output_rf",
}

_DEFAULT_XLSX = "./har_output_rf/rf_metrics_summary.xlsx"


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
        cols      = [str(c).strip() for c in raw.iloc[hdr_row]]
        has_ohlc  = all(c in cols for c in ("Open", "High", "Low", "Close"))
        has_close = "Close" in cols
        if not has_close:
            continue
        registry[sheet] = {
            "sheet_name": sheet,
            "date_col":   date_col,
            "price_cols": ["Open", "High", "Low", "Close"] if has_ohlc else ["Close"],
            "rv_method":  "garman_klass" if has_ohlc else "squared_returns",
        }
    return registry


# ---------------------------------------------------------------------------
# Single-equity pipeline
# ---------------------------------------------------------------------------

def run_equity(
    name: str,
    equity_meta: Dict[str, Any],
    config: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    per_cfg = {**config, **equity_meta}

    try:
        df = load_data(per_cfg)
    except Exception as exc:
        print(f"  ERROR: {exc}")
        return None

    if len(df) < config["min_rows"]:
        print(f"  SKIP -- only {len(df)} rows")
        return None

    rv     = compute_rv(df, per_cfg)
    df_har = build_har_features(rv)
    if len(df_har) < config["min_rows"]:
        print(f"  SKIP -- only {len(df_har)} usable rows")
        return None

    _check_no_lookahead(rv, df_har, n_checks=3)
    splits = split_har_data(df_har, per_cfg)

    n = {k: len(v) for k, v in splits.items()}
    print(f"  rows={len(df_har)}  train={n['train']}  val={n['val']}  "
          f"test={n['test']}  rv={equity_meta['rv_method']}")

    # ── static fit ───────────────────────────────────────────────────────────
    print("  fitting RF (static, 300 trees)...", end=" ", flush=True)
    fit_rf, _ = fit_rf_har(splits, per_cfg)
    imp = fit_rf.diagnostics["importances"]
    print(f"done  imp: RV_d={imp['RV_d']:.3f}  RV_w={imp['RV_w']:.3f}  RV_m={imp['RV_m']:.3f}")

    # ── rolling predictions ──────────────────────────────────────────────────
    test_idx = splits["test"].index
    n_roll   = len(test_idx)
    print(f"  rolling RF ({n_roll} windows x ~0.05s each)...", end=" ", flush=True)
    roll_rf = rolling_rf_predict(df_har, test_idx, per_cfg)
    print("done")

    # ── metrics ──────────────────────────────────────────────────────────────
    train_mean = float(splits["train"]["RV"].mean())

    def _roll_m() -> dict:
        y = splits["test"].loc[roll_rf.index, "RV"].values
        return eval_split(y, roll_rf.values)

    metrics: Dict[str, Any] = {}
    for split, m in fit_rf.diagnostics["split_metrics"].items():
        metrics[f"rf_{split}"] = m
    metrics["roll_rf_test"] = _roll_m()

    r2_s = metrics["rf_test"]["r2"]
    r2_r = metrics["roll_rf_test"]["r2"]
    print(f"  test R2: static={r2_s:.4f}  rolling={r2_r:.4f}")

    return {
        "name":       name,
        "rv_method":  equity_meta["rv_method"],
        "splits":     splits,
        "fit_rf":     fit_rf,
        "roll_rf":    roll_rf,
        "train_mean": train_mean,
        "metrics":    metrics,
    }


# ---------------------------------------------------------------------------
# Per-equity plots
# ---------------------------------------------------------------------------

def _safe(name: str) -> str:
    return re.sub(r"[^\w]", "_", name)[:60]


def _save_static_panel(name: str, fit: HARFit, subdir: Path) -> None:
    vol_a = np.sqrt(np.clip(fit.rv_actual, 0, None))
    vol_f = np.sqrt(np.clip(fit.rv_fitted, 0, None))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7))
    ax1.plot(fit.index, vol_a, color="grey", lw=0.5, alpha=0.7, label="actual")
    for split, color in _SPLIT_COLORS.items():
        mask = fit.split_labels == split
        ax1.plot(fit.index[mask], vol_f[mask], color=color, lw=0.9,
                 label=f"fitted -- {_SPLIT_NAMES[split]}")
    ax1.set(title=f"{name} -- HAR-RF", ylabel="vol (%, sqrt(RV))")
    ax1.legend(fontsize=7)
    mask_t = fit.split_labels == "test"
    ax2.plot(fit.index[mask_t], vol_a[mask_t], color="grey", lw=0.9, alpha=0.8, label="actual")
    ax2.plot(fit.index[mask_t], vol_f[mask_t], color=_SPLIT_COLORS["test"],
             lw=0.9, label="predicted (test)")
    ax2.set(title="Test period", ylabel="vol (%, sqrt(RV))", xlabel="date")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(subdir / f"{_safe(name)}.png", dpi=100)
    plt.close(fig)


def _save_rolling_panel(name, test_idx, splits, fit_rf, roll_rf, config, subdir):
    vol_a = np.sqrt(np.clip(splits["test"]["RV"].values, 0, None))
    mask_t = fit_rf.split_labels == "test"
    vol_s  = np.sqrt(np.clip(fit_rf.rv_fitted[mask_t], 0, None))
    vol_r  = np.sqrt(np.clip(roll_rf.reindex(test_idx).values, 0, None))
    w = config["rolling_window"]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(test_idx, vol_a, color="grey", lw=0.8, alpha=0.7, label="actual")
    ax.plot(test_idx, vol_s, color="C1",   lw=0.9, label="static fitted")
    ax.plot(test_idx, vol_r, color="C3",   lw=0.9, label=f"rolling RF (w={w})")
    ax.set(title=f"{name} -- rolling RF test period", ylabel="vol (%, sqrt(RV))", xlabel="date")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(subdir / f"{_safe(name)}.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Composite
# ---------------------------------------------------------------------------

def build_composite_static(results: Dict) -> Optional[pd.DataFrame]:
    actual_frames, pred_frames = [], []
    for res in results.values():
        splits     = res["splits"]
        train_mean = res["train_mean"]
        test_idx   = splits["test"].index
        norm       = 1.0 / max(train_mean, 1e-10)
        fit_obj    = res["fit_rf"]
        actual_frames.append(pd.Series(splits["test"]["RV"].values * norm, index=test_idx))
        mask = fit_obj.split_labels == "test"
        pred_frames.append(pd.Series(fit_obj.rv_fitted[mask] * norm, index=test_idx))
    if not actual_frames:
        return None
    actual_df = pd.concat(actual_frames, axis=1)
    pred_df   = pd.concat(pred_frames,   axis=1)
    return pd.DataFrame({
        "actual":     actual_df.mean(axis=1),
        "predicted":  pred_df.mean(axis=1),
        "n_equities": actual_df.notna().sum(axis=1),
    }).dropna(subset=["actual", "predicted"])


def build_composite_rolling(results: Dict) -> Optional[pd.DataFrame]:
    actual_frames, pred_frames = [], []
    for res in results.values():
        splits     = res["splits"]
        train_mean = res["train_mean"]
        test_idx   = splits["test"].index
        norm       = 1.0 / max(train_mean, 1e-10)
        roll_preds = res["roll_rf"]
        actual_frames.append(pd.Series(splits["test"]["RV"].values * norm, index=test_idx))
        pred_frames.append((roll_preds * norm).reindex(test_idx))
    if not actual_frames:
        return None
    actual_df = pd.concat(actual_frames, axis=1)
    pred_df   = pd.concat(pred_frames,   axis=1)
    return pd.DataFrame({
        "actual":     actual_df.mean(axis=1),
        "predicted":  pred_df.mean(axis=1),
        "n_equities": actual_df.notna().sum(axis=1),
    }).dropna(subset=["actual", "predicted"])


def save_composite_plot(composite: pd.DataFrame, title: str, color: str, out_path: Path) -> None:
    vol_a = np.sqrt(np.clip(composite["actual"].values, 0, None))
    vol_p = np.sqrt(np.clip(composite["predicted"].values, 0, None))
    idx   = composite.index
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(idx, vol_a, color="grey", lw=0.8, alpha=0.7, label="composite actual (normalised)")
    ax.plot(idx, vol_p, color=color,  lw=1.0, label="composite predicted")
    ax2 = ax.twinx()
    ax2.fill_between(idx, composite["n_equities"], alpha=0.08, color="C0")
    ax2.set_ylabel("# equities contributing", fontsize=8)
    ax2.tick_params(labelsize=7)
    ax.set(title=title, ylabel="normalised vol (sqrt(RV) / train mean)", xlabel="date")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Metrics & reporting
# ---------------------------------------------------------------------------

def build_metrics_df(results: Dict) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        m   = res["metrics"]
        imp = res["fit_rf"].diagnostics["importances"]
        row = {
            "equity":           name,
            "rv_estimator":     "Garman-Klass" if res["rv_method"] == "garman_klass"
                                else "Squared Returns",
            "rf_n_estimators":  300,
            "imp_RV_d":         imp.get("RV_d", float("nan")),
            "imp_RV_w":         imp.get("RV_w", float("nan")),
            "imp_RV_m":         imp.get("RV_m", float("nan")),
        }
        for split in ("train", "val", "test"):
            for metric in ("r2", "rmse", "mae", "n"):
                row[f"rf_{split}_{metric}"] = m.get(f"rf_{split}", {}).get(metric, float("nan"))
        for metric in ("r2", "rmse", "mae", "n"):
            row[f"roll_rf_test_{metric}"] = m.get("roll_rf_test", {}).get(metric, float("nan"))
        rows.append(row)
    return pd.DataFrame(rows).set_index("equity")


def print_equity_report(results: Dict) -> None:
    print(f"\n{'--'*55}")
    print("  HAR-RF  (300 trees static | 100 trees rolling | min_samples_leaf=5)")
    print(f"{'--'*55}")
    print(f"{'Equity':<42} {'Estimator':<16} "
          f"{'Test R2':>8} {'Roll R2':>8} {'RMSE-s':>8} {'RMSE-r':>8}  "
          f"{'imp_d':>6} {'imp_w':>6} {'imp_m':>6}")
    print(f"{'--'*55}")

    for name, res in results.items():
        m   = res["metrics"]
        est = "GK" if res["rv_method"] == "garman_klass" else "Sq.Ret"
        imp = res["fit_rf"].diagnostics["importances"]
        print(f"{name[:41]:<42} {est:<16} "
              f"{m.get('rf_test',      {}).get('r2',   float('nan')):8.4f} "
              f"{m.get('roll_rf_test', {}).get('r2',   float('nan')):8.4f} "
              f"{m.get('rf_test',      {}).get('rmse', float('nan')):8.4f} "
              f"{m.get('roll_rf_test', {}).get('rmse', float('nan')):8.4f}  "
              f"{imp.get('RV_d', float('nan')):6.3f} "
              f"{imp.get('RV_w', float('nan')):6.3f} "
              f"{imp.get('RV_m', float('nan')):6.3f}")

    df = build_metrics_df(results)
    print(f"\n{'='*55}")
    print("  Cross-equity medians -- test period:")
    print(f"{'='*55}")
    for col, label in [("rf_test_r2",      "Static  RF R2 "),
                        ("roll_rf_test_r2", "Rolling RF R2 ")]:
        s = df[col].dropna()
        print(f"  {label}: median={s.median():.4f}  "
              f"range [{s.min():.3f}, {s.max():.3f}]  n={len(s)}")

    print(f"\n  Feature importance medians (mean decrease impurity):")
    for col, label in [("imp_RV_d","RV_d"),("imp_RV_w","RV_w"),("imp_RV_m","RV_m")]:
        s = df[col].dropna()
        print(f"    {label}: median={s.median():.3f}  "
              f"range [{s.min():.3f}, {s.max():.3f}]")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-equity HAR-RF platform (Random Forest, 300 trees static)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python har_rf.py              # run all equities\n"
            "  python har_rf.py --save-xlsx  # run all equities + save Excel\n"
            "  python har_rf.py --save-xlsx /path/to/my.xlsx\n\n"
            "Rolling runtime: ~0.05s/window. Expect ~35 min for 42 equities.\n"
            "Run in the background:  nohup python har_rf.py > rf.log 2>&1 &\n\n"
            "For OLS / Ridge / Lasso / Log-HAR see har_ml.py.\n"
            "For Neural Network see har_nn.py."
        ),
    )
    parser.add_argument(
        "--save-xlsx",
        nargs="?",
        const=_DEFAULT_XLSX,
        metavar="PATH",
        help=f"Export metrics to Excel  (default: {_DEFAULT_XLSX})",
    )
    args = parser.parse_args()

    out_dir = Path(CONFIG["out_dir"])
    (out_dir / "static").mkdir(parents=True, exist_ok=True)
    (out_dir / "rolling").mkdir(parents=True, exist_ok=True)

    print("=== Building equity registry ===")
    registry = build_registry(CONFIG)
    print(f"Found {len(registry)} equities -- processing all\n")
    print("Rolling RF runtime: ~0.05s/window. Expect ~35 min total.\n")

    results: Dict[str, Any] = {}

    for i, (name, equity_meta) in enumerate(registry.items(), 1):
        print(f"[{i:2d}/{len(registry)}] {name}")
        res = run_equity(name, equity_meta, CONFIG)
        if res is None:
            continue

        ti = res["splits"]["test"].index
        _save_static_panel(name, res["fit_rf"],  out_dir / "static")
        _save_rolling_panel(name, ti, res["splits"], res["fit_rf"],
                            res["roll_rf"], CONFIG, out_dir / "rolling")
        results[name] = res

    print(f"\n=== Processed {len(results)}/{len(registry)} equities ===")

    print("\nBuilding composite plots...")
    comp_static = build_composite_static(results)
    if comp_static is not None:
        save_composite_plot(comp_static, "Composite HAR-RF (static)", "C3",
                            out_dir / "composite_rf_static.png")
        cm = eval_split(comp_static["actual"].values, comp_static["predicted"].values)
        print(f"  composite_rf_static.png   R2={cm['r2']:.4f}  RMSE={cm['rmse']:.4f}")

    comp_rolling = build_composite_rolling(results)
    if comp_rolling is not None:
        save_composite_plot(comp_rolling, "Composite HAR-RF (rolling)", "C5",
                            out_dir / "composite_rf_rolling.png")
        cm = eval_split(comp_rolling["actual"].values, comp_rolling["predicted"].values)
        print(f"  composite_rf_rolling.png  R2={cm['r2']:.4f}  RMSE={cm['rmse']:.4f}")

    print_equity_report(results)

    metrics_df = build_metrics_df(results)
    if args.save_xlsx:
        xlsx_path = Path(args.save_xlsx)
        xlsx_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_df.to_excel(xlsx_path, index=True)
        print(f"\nSaved: {xlsx_path.resolve()}")
    else:
        print(f"\nTip -- re-run with  --save-xlsx  to export to Excel.")
        print(f"  python har_rf.py --save-xlsx")

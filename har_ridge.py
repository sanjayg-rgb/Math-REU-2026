"""
Multi-equity HAR-Ridge platform.

Fits Ridge regression (L2-regularised OLS) on the standard HAR feature set
(RV_d, RV_w, RV_m). Lambda (alpha) is selected on the training split by 5-fold
CV over 50 values log-spaced in [1e-4, 1e4]. A fixed rolling-window refit then
walks forward over the test period using the training-set lambda.

Usage:
    python har_ridge.py              # run all equities
    python har_ridge.py --save-xlsx  # also export metrics to Excel
    python har_ridge.py --save-xlsx /path/to/out.xlsx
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
from sklearn.linear_model import Ridge

from har_utils import (
    DEFAULT_CONFIG,
    load_data, compute_rv,
    build_har_features,
    _check_no_lookahead,
    split_har_data,
    fit_ridge_har,
    rolling_ml_predict,
    eval_split,
    HARFit,
    _SPLIT_COLORS, _SPLIT_NAMES,
)

CONFIG: Dict[str, Any] = {
    **DEFAULT_CONFIG,
    "data_path":   "/Users/sanjaygopalakrishnan/Downloads/Equities Index Catalogue –  26 years.xlsx",
    "skip_sheets": ["Table of Contents"],
    "min_rows":    500,
    "out_dir":     "./har_output_ridge",
}

_DEFAULT_XLSX = "./har_output_ridge/ridge_metrics_summary.xlsx"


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

    print("  fitting Ridge (static, 5-fold CV)...", end=" ", flush=True)
    fit_ridge, ridge_model = fit_ridge_har(splits, per_cfg)
    alpha = fit_ridge.diagnostics["alpha"]
    print(f"done  α={alpha:.4g}")

    test_idx = splits["test"].index
    n_roll   = len(test_idx)
    print(f"  rolling Ridge ({n_roll} windows, α fixed)...", end=" ", flush=True)
    roll_ridge = rolling_ml_predict(df_har, test_idx, per_cfg, Ridge, alpha=alpha)
    print("done")

    train_mean = float(splits["train"]["RV"].mean())

    def _roll_m() -> dict:
        y = splits["test"].loc[roll_ridge.index, "RV"].values
        return eval_split(y, roll_ridge.values)

    metrics: Dict[str, Any] = {}
    for split, m in fit_ridge.diagnostics["split_metrics"].items():
        metrics[f"ridge_{split}"] = m
    metrics["roll_ridge_test"] = _roll_m()

    r2_s = metrics["ridge_test"]["r2"]
    r2_r = metrics["roll_ridge_test"]["r2"]
    print(f"  test R2: static={r2_s:.4f}  rolling={r2_r:.4f}")

    return {
        "name":        name,
        "rv_method":   equity_meta["rv_method"],
        "splits":      splits,
        "fit_ridge":   fit_ridge,
        "roll_ridge":  roll_ridge,
        "train_mean":  train_mean,
        "metrics":     metrics,
    }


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
    ax1.set(title=f"{name} -- HAR-Ridge", ylabel="vol (%, sqrt(RV))")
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


def _save_rolling_panel(name, test_idx, splits, fit_ridge, roll_ridge, config, subdir):
    vol_a  = np.sqrt(np.clip(splits["test"]["RV"].values, 0, None))
    mask_t = fit_ridge.split_labels == "test"
    vol_s  = np.sqrt(np.clip(fit_ridge.rv_fitted[mask_t], 0, None))
    vol_r  = np.sqrt(np.clip(roll_ridge.reindex(test_idx).values, 0, None))
    w = config["rolling_window"]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(test_idx, vol_a, color="grey", lw=0.8, alpha=0.7, label="actual")
    ax.plot(test_idx, vol_s, color="C1",   lw=0.9, label="static fitted")
    ax.plot(test_idx, vol_r, color="C4",   lw=0.9, label=f"rolling Ridge (w={w})")
    ax.set(title=f"{name} -- rolling Ridge test period", ylabel="vol (%, sqrt(RV))", xlabel="date")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(subdir / f"{_safe(name)}.png", dpi=100)
    plt.close(fig)


def build_composite_static(results: Dict) -> Optional[pd.DataFrame]:
    actual_frames, pred_frames = [], []
    for res in results.values():
        splits     = res["splits"]
        train_mean = res["train_mean"]
        test_idx   = splits["test"].index
        norm       = 1.0 / max(train_mean, 1e-10)
        fit_obj    = res["fit_ridge"]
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
        roll_preds = res["roll_ridge"]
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


def build_metrics_df(results: Dict) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        m   = res["metrics"]
        p   = res["fit_ridge"].params
        row = {
            "equity":           name,
            "rv_estimator":     "Garman-Klass" if res["rv_method"] == "garman_klass"
                                else "Squared Returns",
            "ridge_alpha":      res["fit_ridge"].diagnostics["alpha"],
            "ridge_n_nonzero":  res["fit_ridge"].diagnostics["n_nonzero"],
            "beta_const":       p.get("const",  {}).get("mean", float("nan")),
            "beta_RVd":         p.get("RV_d",   {}).get("mean", float("nan")),
            "beta_RVw":         p.get("RV_w",   {}).get("mean", float("nan")),
            "beta_RVm":         p.get("RV_m",   {}).get("mean", float("nan")),
        }
        for split in ("train", "val", "test"):
            for metric in ("r2", "rmse", "mae", "n"):
                row[f"ridge_{split}_{metric}"] = m.get(f"ridge_{split}", {}).get(metric, float("nan"))
        for metric in ("r2", "rmse", "mae", "n"):
            row[f"roll_ridge_test_{metric}"] = m.get("roll_ridge_test", {}).get(metric, float("nan"))
        rows.append(row)
    return pd.DataFrame(rows).set_index("equity")


def print_equity_report(results: Dict) -> None:
    print(f"\n{'--'*55}")
    print("  HAR-Ridge  (5-fold CV alpha | rolling: fixed alpha)")
    print(f"{'--'*55}")
    print(f"{'Equity':<42} {'Estimator':<16} "
          f"{'Test R2':>8} {'Roll R2':>8} {'RMSE-s':>8} {'RMSE-r':>8}  {'alpha':>10}")
    print(f"{'--'*55}")
    for name, res in results.items():
        m   = res["metrics"]
        est = "GK" if res["rv_method"] == "garman_klass" else "Sq.Ret"
        a   = res["fit_ridge"].diagnostics["alpha"]
        print(f"{name[:41]:<42} {est:<16} "
              f"{m.get('ridge_test',      {}).get('r2',   float('nan')):8.4f} "
              f"{m.get('roll_ridge_test', {}).get('r2',   float('nan')):8.4f} "
              f"{m.get('ridge_test',      {}).get('rmse', float('nan')):8.4f} "
              f"{m.get('roll_ridge_test', {}).get('rmse', float('nan')):8.4f}  "
              f"{a:10.4g}")

    df = build_metrics_df(results)
    print(f"\n{'='*55}")
    print("  Cross-equity medians -- test period:")
    print(f"{'='*55}")
    for col, label in [("ridge_test_r2",      "Static  Ridge R2"),
                        ("roll_ridge_test_r2", "Rolling Ridge R2")]:
        s = df[col].dropna()
        print(f"  {label}: median={s.median():.4f}  "
              f"range [{s.min():.3f}, {s.max():.3f}]  n={len(s)}")
    s = df["ridge_alpha"].dropna()
    print(f"\n  Ridge alpha (CV-selected): median={s.median():.4g}  "
          f"range [{s.min():.4g}, {s.max():.4g}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-equity HAR-Ridge platform (L2 regularisation, 5-fold CV alpha)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python har_ridge.py              # run all equities\n"
            "  python har_ridge.py --save-xlsx  # run all equities + save Excel\n"
            "  python har_ridge.py --save-xlsx /path/to/my.xlsx\n"
        ),
    )
    parser.add_argument("--save-xlsx", nargs="?", const=_DEFAULT_XLSX, metavar="PATH",
                        help=f"Export metrics to Excel (default: {_DEFAULT_XLSX})")
    args = parser.parse_args()

    out_dir = Path(CONFIG["out_dir"])
    static_dir  = out_dir / "static"
    rolling_dir = out_dir / "rolling"
    for d in (out_dir, static_dir, rolling_dir):
        d.mkdir(parents=True, exist_ok=True)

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

        _save_static_panel(name, res["fit_ridge"], static_dir)
        _save_rolling_panel(
            name, res["splits"]["test"].index,
            res["splits"], res["fit_ridge"], res["roll_ridge"],
            CONFIG, rolling_dir,
        )

    if not results:
        print("No equities processed.")
    else:
        print_equity_report(results)

        comp_s = build_composite_static(results)
        comp_r = build_composite_rolling(results)
        if comp_s is not None:
            save_composite_plot(comp_s, "Composite HAR-Ridge (static, normalised)",
                                "C2", out_dir / "composite_static.png")
        if comp_r is not None:
            save_composite_plot(comp_r, "Composite HAR-Ridge (rolling, normalised)",
                                "C4", out_dir / "composite_rolling.png")

        if args.save_xlsx:
            xlsx_path = args.save_xlsx
            build_metrics_df(results).to_excel(xlsx_path, index=True)
            print(f"\nSaved: {xlsx_path}")
        else:
            print(f"\nTip: python har_ridge.py --save-xlsx  to export metrics to Excel.")

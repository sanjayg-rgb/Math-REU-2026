"""
Multi-equity ML volatility platform — Baseline / Ridge / Lasso / Log-HAR.

Auto-discovers every index sheet in the Excel file on each run.
Add or remove sheets in Excel, re-run, and the equity count updates automatically.

Baseline, Ridge, and Lasso use the same raw-RV HAR features (RV_d, RV_w, RV_m)
as Standard HAR, so they are directly comparable. Log-HAR (OLS on log(RV))
is also included here as a reference model alongside the ML models.

Models:
  Static (fit once on training split):
    [1] Baseline  — plain OLS via sklearn (should match Standard HAR exactly)
    [2] Ridge     — L2-regularised OLS; lambda selected by 5-fold CV on training set
    [3] Lasso     — L1-regularised OLS; lambda selected by 5-fold CV; may zero lags
    [4] Log-HAR   — OLS on log(RV) ~ log(RV_d,w,m); back-transformed for comparison
  Rolling (refit daily on trailing CONFIG["rolling_window"] days):
    [5] Rolling Baseline
    [6] Rolling Ridge   (fixed alpha from training-set CV)
    [7] Rolling Lasso   (fixed alpha from training-set CV)
    [8] Rolling Log-HAR

Output written to CONFIG["out_dir"]:
  baseline/  ridge/  lasso/  loghar/
  rolling_baseline/  rolling_ridge/  rolling_lasso/  rolling_loghar/
  composite_<model>.png — normalised cross-equity composite (one per model)

Run the analysis:
    python har_ml.py

Save per-equity results to CSV:
    python har_ml.py --save-csv
    python har_ml.py --save-csv /path/to/my_ml_report.csv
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
from sklearn.linear_model import LinearRegression, Ridge, Lasso

from har_utils import (
    DEFAULT_CONFIG,
    load_data, compute_rv,
    build_har_features, build_log_har_features,
    _check_no_lookahead,
    split_har_data,
    fit_baseline_har, fit_ridge_har, fit_lasso_har,
    fit_log_har_ols,
    rolling_ml_predict,
    rolling_window_predict,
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
    "out_dir":     "./har_output_ml",
}

_OUT_DIRS = [
    "baseline", "ridge", "lasso", "loghar",
    "rolling_baseline", "rolling_ridge", "rolling_lasso", "rolling_loghar",
]
_DEFAULT_CSV = "./har_output_ml/ml_metrics_summary.csv"


# ---------------------------------------------------------------------------
# Registry — auto-discovered from the workbook
# ---------------------------------------------------------------------------

def build_registry(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Scan every sheet, return per-equity config overrides.

    Prints the equity count each run so it reflects any edits to the Excel file.
    """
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
    """Run all 8 model variants (4 static + 4 rolling) for one equity."""
    per_cfg = {**config, **equity_meta}

    try:
        df = load_data(per_cfg)
    except Exception as exc:
        print(f"  ERROR: {exc}")
        return None

    if len(df) < config["min_rows"]:
        print(f"  SKIP — only {len(df)} rows")
        return None

    rv     = compute_rv(df, per_cfg)
    df_har = build_har_features(rv)
    if len(df_har) < config["min_rows"]:
        print(f"  SKIP — only {len(df_har)} usable rows after warm-up")
        return None

    df_loghar = build_log_har_features(rv)

    _check_no_lookahead(rv, df_har, n_checks=3)
    splits       = split_har_data(df_har,    per_cfg)
    splits_loghar = split_har_data(df_loghar, per_cfg)

    n = {k: len(v) for k, v in splits.items()}
    print(f"  rows={len(df_har)}  train={n['train']}  val={n['val']}  test={n['test']}  rv={equity_meta['rv_method']}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_base,   _  = fit_baseline_har(splits, per_cfg)
        fit_ridge,  _  = fit_ridge_har(splits, per_cfg)
        fit_lasso,  _  = fit_lasso_har(splits, per_cfg)
        fit_loghar, _  = fit_log_har_ols(splits_loghar, per_cfg)

    alpha_ridge = fit_ridge.diagnostics["alpha"]
    alpha_lasso = fit_lasso.diagnostics["alpha"]
    print(f"  Ridge α={alpha_ridge:.4g}  Lasso α={alpha_lasso:.4g}  "
          f"Lasso nonzero={fit_lasso.diagnostics['n_nonzero']}/3")

    test_idx = splits["test"].index
    print(f"  rolling refits ({len(test_idx)} days × 4 models)...")
    roll_base   = rolling_ml_predict(df_har,    test_idx, per_cfg, LinearRegression)
    roll_ridge  = rolling_ml_predict(df_har,    test_idx, per_cfg, Ridge, alpha=alpha_ridge)
    roll_lasso  = rolling_ml_predict(df_har,    test_idx, per_cfg, Lasso, alpha=alpha_lasso)
    roll_loghar = rolling_window_predict(df_loghar, test_idx, per_cfg,
                                         target_col="log_RV",
                                         feature_cols=["log_RV_d", "log_RV_w", "log_RV_m"],
                                         back_transform=np.exp)

    train_mean = float(splits["train"]["RV"].mean())

    def _roll_m(preds):
        if preds.empty:
            return {"r2": float("nan"), "rmse": float("nan"), "mae": float("nan"), "n": 0}
        y = splits["test"].loc[preds.index, "RV"].values
        return eval_split(y, preds.values)

    metrics = {
        **{f"base_{k}":   v for k, v in fit_base.diagnostics["split_metrics"].items()},
        **{f"ridge_{k}":  v for k, v in fit_ridge.diagnostics["split_metrics"].items()},
        **{f"lasso_{k}":  v for k, v in fit_lasso.diagnostics["split_metrics"].items()},
        **{f"loghar_{k}": v for k, v in fit_loghar.diagnostics["split_metrics"].items()},
        "roll_base_test":   _roll_m(roll_base),
        "roll_ridge_test":  _roll_m(roll_ridge),
        "roll_lasso_test":  _roll_m(roll_lasso),
        "roll_loghar_test": _roll_m(roll_loghar),
    }

    print(f"  base={metrics['base_test']['r2']:.4f}  "
          f"ridge={metrics['ridge_test']['r2']:.4f}  "
          f"lasso={metrics['lasso_test']['r2']:.4f}  "
          f"loghar={metrics['loghar_test']['r2']:.4f}")
    print(f"  roll_base={metrics['roll_base_test']['r2']:.4f}  "
          f"roll_ridge={metrics['roll_ridge_test']['r2']:.4f}  "
          f"roll_lasso={metrics['roll_lasso_test']['r2']:.4f}  "
          f"roll_loghar={metrics['roll_loghar_test']['r2']:.4f}")

    return {
        "name":           name,
        "rv_method":      equity_meta["rv_method"],
        "splits":         splits,
        "splits_loghar":  splits_loghar,
        "fit_base":       fit_base,
        "fit_ridge":      fit_ridge,
        "fit_lasso":      fit_lasso,
        "fit_loghar":     fit_loghar,
        "roll_base":      roll_base,
        "roll_ridge":     roll_ridge,
        "roll_lasso":     roll_lasso,
        "roll_loghar":    roll_loghar,
        "params_base":    fit_base.params,
        "params_ridge":   fit_ridge.params,
        "params_lasso":   fit_lasso.params,
        "params_loghar":  fit_loghar.params,
        "alpha_ridge":    alpha_ridge,
        "alpha_lasso":    alpha_lasso,
        "n_nonzero_lasso": fit_lasso.diagnostics["n_nonzero"],
        "train_mean":     train_mean,
        "metrics":        metrics,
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
                 label=f"fitted — {_SPLIT_NAMES[split]}")
    ax1.set(title=f"{name} — {fit.name}", ylabel="vol (%, √RV)")
    ax1.legend(fontsize=7)
    mask_t = fit.split_labels == "test"
    ax2.plot(fit.index[mask_t], vol_a[mask_t], color="grey", lw=0.9, alpha=0.8, label="actual")
    ax2.plot(fit.index[mask_t], vol_f[mask_t], color=_SPLIT_COLORS["test"],
             lw=0.9, label="predicted (test)")
    ax2.set(title="Test period", ylabel="vol (%, √RV)", xlabel="date")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(subdir / f"{_safe(name)}.png", dpi=100)
    plt.close(fig)


def _save_rolling_panel(name, test_idx, splits, fit_static, roll_preds, config, subdir, color) -> None:
    vol_a = np.sqrt(np.clip(splits["test"]["RV"].values, 0, None))
    mask_t = fit_static.split_labels == "test"
    vol_s = np.sqrt(np.clip(fit_static.rv_fitted[mask_t], 0, None))
    vol_r = np.sqrt(np.clip(roll_preds.reindex(test_idx).values, 0, None))
    w = config["rolling_window"]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(test_idx, vol_a, color="grey", lw=0.8, alpha=0.7, label="actual")
    ax.plot(test_idx, vol_s, color="C1",  lw=0.9, label="static fitted")
    ax.plot(test_idx, vol_r, color=color, lw=0.9, label=f"rolling (w={w})")
    ax.set(title=f"{name} — rolling test period", ylabel="vol (%, √RV)", xlabel="date")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(subdir / f"{_safe(name)}.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Composite (cross-equity normalised average)
# ---------------------------------------------------------------------------

def build_composite(results: Dict, model_key: str) -> Optional[pd.DataFrame]:
    actual_frames, pred_frames = [], []
    for res in results.values():
        splits     = res["splits"]
        train_mean = res["train_mean"]
        test_idx   = splits["test"].index
        norm       = 1.0 / max(train_mean, 1e-10)

        fit_or_preds = res.get(model_key)
        if fit_or_preds is None:
            continue

        actual_frames.append(pd.Series(splits["test"]["RV"].values * norm, index=test_idx))

        if isinstance(fit_or_preds, HARFit):
            mask = fit_or_preds.split_labels == "test"
            pred_frames.append(pd.Series(fit_or_preds.rv_fitted[mask] * norm, index=test_idx))
        else:
            pred_frames.append((fit_or_preds * norm).reindex(test_idx))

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
    ax.set(title=title, ylabel="normalised vol (√RV / train mean)", xlabel="date")
    lines1, labs1 = ax.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labs1 + labs2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Metrics & reporting
# ---------------------------------------------------------------------------

def _sig_stars(p: float) -> str:
    if np.isnan(p): return "n/a"
    if p < 0.001:   return "***"
    if p < 0.01:    return "**"
    if p < 0.05:    return "*"
    return ""


def build_metrics_df(results: Dict) -> pd.DataFrame:
    """Full per-equity results table.

    Columns per model (base / ridge / lasso / loghar):
      {model}_{train|val|test}_{r2|rmse|mae|n}
      roll_{model}_test_{r2|rmse|mae|n}
      {model}_alpha, {model}_n_nonzero          (ridge/lasso; NaN for others)
      {model}_beta0, {model}_beta_RVd/RVw/RVm   (coefficients; loghar uses log-scale)
      loghar_beta_RVd_sig etc.                   (sig stars — only loghar has p-values)
    """
    raw_feat_cols = ["RV_d", "RV_w", "RV_m"]
    log_feat_map  = {"log_RV_d": "beta_RVd", "log_RV_w": "beta_RVw", "log_RV_m": "beta_RVm"}
    rows = []

    for name, res in results.items():
        m   = res["metrics"]
        row: dict = {
            "equity":       name,
            "rv_estimator": "Garman-Klass" if res.get("rv_method") == "garman_klass"
                            else "Squared Returns",
        }

        # metrics
        for model in ("base", "ridge", "lasso", "loghar"):
            for split in ("train", "val", "test"):
                key = f"{model}_{split}"
                for metric in ("r2", "rmse", "mae", "n"):
                    row[f"{model}_{split}_{metric}"] = m.get(key, {}).get(metric, float("nan"))
        for roll in ("roll_base_test", "roll_ridge_test", "roll_lasso_test", "roll_loghar_test"):
            for metric in ("r2", "rmse", "mae", "n"):
                row[f"{roll}_{metric}"] = m.get(roll, {}).get(metric, float("nan"))

        # sklearn model coefficients (no p-values)
        for model_key, param_key in [("base", "params_base"), ("ridge", "params_ridge"), ("lasso", "params_lasso")]:
            params = res.get(param_key) or {}
            row[f"{model_key}_alpha"]     = res.get(f"alpha_{model_key}", float("nan"))
            row[f"{model_key}_n_nonzero"] = res.get(f"n_nonzero_{model_key}", float("nan"))
            row[f"{model_key}_beta0"]     = params.get("const", {}).get("mean", float("nan"))
            for col in raw_feat_cols:
                row[f"{model_key}_beta_{col}"] = params.get(col, {}).get("mean", float("nan"))

        # Log-HAR coefficients (OLS — has p-values)
        lp = res.get("params_loghar") or {}
        row["loghar_alpha"]     = float("nan")
        row["loghar_n_nonzero"] = float("nan")
        row["loghar_beta0"]     = lp.get("const",     {}).get("mean", float("nan"))
        row["loghar_beta0_sig"] = _sig_stars(lp.get("const", {}).get("pvalue", float("nan")))
        for internal, friendly in log_feat_map.items():
            row[f"loghar_{friendly}"]     = lp.get(internal, {}).get("mean",   float("nan"))
            row[f"loghar_{friendly}_sig"] = _sig_stars(lp.get(internal, {}).get("pvalue", float("nan")))

        rows.append(row)
    return pd.DataFrame(rows).set_index("equity")


def print_equity_report(results: Dict) -> None:
    """Print per-equity performance and coefficient table to terminal."""

    # --- ML models (sklearn — no p-values) ---
    ml_models = [
        ("base",  "Baseline OLS", "roll_base_test",  None),
        ("ridge", "Ridge",        "roll_ridge_test",  "alpha_ridge"),
        ("lasso", "Lasso",        "roll_lasso_test",  "alpha_lasso"),
    ]
    for model_prefix, model_label, roll_m_key, alpha_key in ml_models:
        w = 130 if alpha_key else 112
        print(f"\n{'─'*w}")
        print(f"  {model_label}"
              + ("  (λ selected by 5-fold CV on training split)" if alpha_key else ""))
        print(f"{'─'*w}")
        print(f"{'Equity':<42} {'Estimator':<16} "
              f"{'Test R²':>8} {'Roll R²':>8} {'RMSE-s':>8} {'RMSE-r':>8}  "
              f"{'β_RVd':<11} {'β_RVw':<11} {'β_RVm':<11}"
              + ("  α(CV)    nonzero" if alpha_key else ""))
        print(f"{'─'*w}")

        for name, res in results.items():
            m      = res["metrics"]
            params = res.get(f"params_{model_prefix}") or {}
            est    = "GK" if res.get("rv_method") == "garman_klass" else "Sq.Ret"

            test_r2   = m.get(f"{model_prefix}_test", {}).get("r2",   float("nan"))
            test_rmse = m.get(f"{model_prefix}_test", {}).get("rmse", float("nan"))
            roll_r2   = m.get(roll_m_key,             {}).get("r2",   float("nan"))
            roll_rmse = m.get(roll_m_key,             {}).get("rmse", float("nan"))

            def _b(col): return f"{params[col]['mean']:+.4f}" if col in params else "—"
            line = (f"{name[:41]:<42} {est:<16} "
                    f"{test_r2:8.4f} {roll_r2:8.4f} {test_rmse:8.4f} {roll_rmse:8.4f}  "
                    f"{_b('RV_d'):<11} {_b('RV_w'):<11} {_b('RV_m'):<11}")
            if alpha_key:
                alpha = res.get(alpha_key, float("nan"))
                n_nz  = res.get(f"n_nonzero_{model_prefix}", float("nan"))
                line += f"  {alpha:8.4g}   {n_nz}/3"
            print(line)

    # --- Log-HAR (statsmodels OLS — has p-values) ---
    print(f"\n{'─'*120}")
    print("  Log-HAR  (OLS on log(RV); back-transformed to raw-RV scale; p-values from Newey-West HAC)")
    print(f"{'─'*120}")
    print(f"{'Equity':<42} {'Estimator':<16} "
          f"{'Test R²':>8} {'Roll R²':>8} {'RMSE-s':>8} {'RMSE-r':>8}  "
          f"{'β_RVd':<14} {'β_RVw':<14} {'β_RVm':<14}")
    print(f"{'─'*120}")

    for name, res in results.items():
        m      = res["metrics"]
        params = res.get("params_loghar") or {}
        est    = "GK" if res.get("rv_method") == "garman_klass" else "Sq.Ret"

        test_r2   = m.get("loghar_test", {}).get("r2",   float("nan"))
        test_rmse = m.get("loghar_test", {}).get("rmse", float("nan"))
        roll_r2   = m.get("roll_loghar_test", {}).get("r2",   float("nan"))
        roll_rmse = m.get("roll_loghar_test", {}).get("rmse", float("nan"))

        def _lb(internal):
            if internal not in params:
                return "—             "
            p     = params[internal]
            stars = _sig_stars(p.get("pvalue", float("nan")))
            return f"{p['mean']:+.4f}{stars}"

        line = (f"{name[:41]:<42} {est:<16} "
                f"{test_r2:8.4f} {roll_r2:8.4f} {test_rmse:8.4f} {roll_rmse:8.4f}  "
                f"{_lb('log_RV_d'):<14} {_lb('log_RV_w'):<14} {_lb('log_RV_m'):<14}")
        print(line)

    print("\n  *** p<0.001  ** p<0.01  * p<0.05  (Log-HAR only; sklearn models have no p-values)")
    print("  Ridge/Lasso coefficients are shrunk — not directly comparable to OLS estimates.\n")

    # --- cross-equity medians ---
    df = build_metrics_df(results)
    print(f"{'─'*65}")
    print("  Cross-equity medians — test period:")
    print(f"{'─'*65}")
    for col, label in [
        ("base_test_r2",        "Static  Baseline  R²"),
        ("ridge_test_r2",       "Static  Ridge     R²"),
        ("lasso_test_r2",       "Static  Lasso     R²"),
        ("loghar_test_r2",      "Static  Log-HAR   R²"),
        ("roll_base_test_r2",   "Rolling Baseline  R²"),
        ("roll_ridge_test_r2",  "Rolling Ridge     R²"),
        ("roll_lasso_test_r2",  "Rolling Lasso     R²"),
        ("roll_loghar_test_r2", "Rolling Log-HAR   R²"),
    ]:
        s = df[col].dropna()
        print(f"  {label}: median={s.median():.4f}  "
              f"range [{s.min():.3f}, {s.max():.3f}]  n={len(s)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-equity ML platform (Baseline / Ridge / Lasso / Log-HAR)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python har_ml.py                              # run analysis, print report\n"
            f"  python har_ml.py --save-csv                  # save to {_DEFAULT_CSV}\n"
            "  python har_ml.py --save-csv my_results.csv   # save to custom path\n\n"
            "Edit the Excel file to add/remove equities — the registry auto-updates on re-run."
        ),
    )
    parser.add_argument(
        "--save-csv",
        nargs="?",
        const=_DEFAULT_CSV,
        metavar="PATH",
        help=f"Export metrics + coefficients to CSV  (default: {_DEFAULT_CSV})",
    )
    args = parser.parse_args()

    out_dir = Path(CONFIG["out_dir"])
    for sub in _OUT_DIRS:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    print("=== Building equity registry ===")
    registry = build_registry(CONFIG)
    print(f"Found {len(registry)} equities — processing all\n")

    results: Dict[str, Any] = {}

    for i, (name, equity_meta) in enumerate(registry.items(), 1):
        print(f"[{i:2d}/{len(registry)}] {name}")
        res = run_equity(name, equity_meta, CONFIG)
        if res is None:
            continue

        ti = res["splits"]["test"].index
        _save_static_panel(name, res["fit_base"],   out_dir / "baseline")
        _save_static_panel(name, res["fit_ridge"],  out_dir / "ridge")
        _save_static_panel(name, res["fit_lasso"],  out_dir / "lasso")
        _save_static_panel(name, res["fit_loghar"], out_dir / "loghar")
        _save_rolling_panel(name, ti, res["splits"], res["fit_base"],   res["roll_base"],   CONFIG, out_dir / "rolling_baseline", "C3")
        _save_rolling_panel(name, ti, res["splits"], res["fit_ridge"],  res["roll_ridge"],  CONFIG, out_dir / "rolling_ridge",    "C6")
        _save_rolling_panel(name, ti, res["splits"], res["fit_lasso"],  res["roll_lasso"],  CONFIG, out_dir / "rolling_lasso",    "C8")
        _save_rolling_panel(name, ti, res["splits"], res["fit_loghar"], res["roll_loghar"], CONFIG, out_dir / "rolling_loghar",   "C9")

        results[name] = res

    print(f"\n=== Processed {len(results)}/{len(registry)} equities ===")

    # --- composite plots ---
    composite_specs = [
        ("fit_base",    "Composite Baseline OLS (static)",  "C1",  "composite_baseline_static.png"),
        ("fit_ridge",   "Composite Ridge (static)",          "C4",  "composite_ridge_static.png"),
        ("fit_lasso",   "Composite Lasso (static)",          "C5",  "composite_lasso_static.png"),
        ("fit_loghar",  "Composite Log-HAR (static)",        "C7",  "composite_loghar_static.png"),
        ("roll_base",   "Composite Baseline OLS (rolling)", "C3",  "composite_baseline_rolling.png"),
        ("roll_ridge",  "Composite Ridge (rolling)",         "C6",  "composite_ridge_rolling.png"),
        ("roll_lasso",  "Composite Lasso (rolling)",         "C8",  "composite_lasso_rolling.png"),
        ("roll_loghar", "Composite Log-HAR (rolling)",       "C9",  "composite_loghar_rolling.png"),
    ]
    print("\nBuilding composite plots...")
    for model_key, title, color, fname in composite_specs:
        comp = build_composite(results, model_key)
        if comp is not None:
            save_composite_plot(comp, title, color, out_dir / fname)
            cm = eval_split(comp["actual"].values, comp["predicted"].values)
            print(f"  {fname:46s}  R²={cm['r2']:.4f}  RMSE={cm['rmse']:.4f}")

    # --- terminal report (always printed) ---
    print_equity_report(results)

    # --- optional CSV save ---
    metrics_df = build_metrics_df(results)
    if args.save_csv:
        csv_path = Path(args.save_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_df.to_csv(csv_path)
        print(f"\nSaved: {csv_path.resolve()}")
    else:
        print(f"\nTip — to export this table to CSV, re-run with:")
        print(f"  python har_ml.py --save-csv")
        print(f"  python har_ml.py --save-csv /path/to/my_ml_report.csv")

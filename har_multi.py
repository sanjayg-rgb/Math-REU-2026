"""
Multi-equity HAR-RV platform — 6 model variants.

Auto-discovers every index sheet in the Excel file on each run. Add or
remove sheets in Excel, re-run, and output updates automatically.

Models run per equity (all independent, no content mixed between them):
  Static  (fit once on training split, fixed for test):
    [1] Standard HAR   raw RV ~ RV_d + RV_w + RV_m
    [2] Log-HAR        log(RV) ~ log(RV_d) + log(RV_w) + log(RV_m), back-transformed
    [3] LevHAR         raw RV ~ RV_d + RV_w + RV_m + lev_d (neg-return leverage)
  Rolling (refit daily on trailing CONFIG["rolling_window"] days):
    [4] Rolling Standard HAR
    [5] Rolling Log-HAR
    [6] Rolling LevHAR

Output written to CONFIG["out_dir"]:
  static/<equity>.png          — 2-panel static HAR
  loghar/<equity>.png          — 2-panel Log-HAR
  levhar/<equity>.png          — 2-panel LevHAR
  rolling_std/<equity>.png     — test-period rolling Standard HAR
  rolling_log/<equity>.png     — test-period rolling Log-HAR
  rolling_lev/<equity>.png     — test-period rolling LevHAR
  composite_<model>.png        — normalised cross-equity composite (one per model)

Run the analysis:
    python har_multi.py

Save the per-equity report to CSV:
    python har_multi.py --save-csv
    python har_multi.py --save-csv /path/to/my_report.csv

Per-equity CSV includes: rv_estimator, Test R² / RMSE for all 6 models,
β_RVd / β_RVw / β_RVm (+ β_lev for LevHAR) with significance stars,
for all three static models.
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
    build_har_features, build_log_har_features, build_levhar_features,
    _check_no_lookahead,
    split_har_data,
    fit_har_ols, fit_log_har_ols, fit_levhar_ols,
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
    "out_dir":     "./har_output",
}

_OUT_DIRS   = ["static", "loghar", "levhar", "rolling_std", "rolling_log", "rolling_lev"]
_DEFAULT_CSV = "./har_output/metrics_summary.csv"


# ---------------------------------------------------------------------------
# Significance stars & coefficient helpers
# ---------------------------------------------------------------------------

def _sig_stars(p: float) -> str:
    """Convert p-value to APA-style significance marker."""
    if np.isnan(p):
        return "n/a"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _coefs_to_dict(params: Optional[dict], prefix: str, renames: Optional[dict] = None) -> dict:
    """Extract beta coefficients and significance stars from a params dict.

    renames maps internal statsmodels column names → user-friendly CSV column names.
    Output: {f"{prefix}_{col}": beta, f"{prefix}_{col}_sig": stars, ...}
    """
    if params is None:
        return {}
    renames = renames or {}
    out: dict = {}
    for key, vals in params.items():
        col = renames.get(key, key)
        out[f"{prefix}_{col}"]     = round(vals.get("mean",   float("nan")), 6)
        out[f"{prefix}_{col}_sig"] = _sig_stars(vals.get("pvalue", float("nan")))
    return out


# Rename maps: statsmodels column name → clean CSV header
_STD_RENAMES = {"const": "beta0", "RV_d": "beta_RVd", "RV_w": "beta_RVw", "RV_m": "beta_RVm"}
_LOG_RENAMES = {"const": "beta0", "log_RV_d": "beta_RVd", "log_RV_w": "beta_RVw", "log_RV_m": "beta_RVm"}
_LEV_RENAMES = {"const": "beta0", "RV_d": "beta_RVd", "RV_w": "beta_RVw", "RV_m": "beta_RVm", "lev_d": "beta_lev"}


# ---------------------------------------------------------------------------
# Registry — auto-discovered from the workbook on every run
# ---------------------------------------------------------------------------

def build_registry(config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Scan every sheet, return per-equity config overrides."""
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
    """Run all 6 HAR variants for one equity. Returns result dict or None if skipped."""
    per_cfg = {**config, **equity_meta}

    try:
        df = load_data(per_cfg)
    except Exception as exc:
        print(f"  ERROR: {exc}")
        return None

    if len(df) < config["min_rows"]:
        print(f"  SKIP — only {len(df)} rows")
        return None

    rv    = compute_rv(df, per_cfg)
    close = df["Close"] if "Close" in df.columns else None

    df_har    = build_har_features(rv)
    df_loghar = build_log_har_features(rv)
    df_levhar = build_levhar_features(rv, close) if close is not None else None

    if len(df_har) < config["min_rows"]:
        print(f"  SKIP — only {len(df_har)} usable rows after warm-up")
        return None

    _check_no_lookahead(rv, df_har, n_checks=3)

    splits_har    = split_har_data(df_har,    per_cfg)
    splits_loghar = split_har_data(df_loghar, per_cfg)
    splits_levhar = split_har_data(df_levhar, per_cfg) if df_levhar is not None else None

    n = {k: len(v) for k, v in splits_har.items()}
    print(f"  rows={len(df_har)}  train={n['train']}  val={n['val']}  test={n['test']}  rv={equity_meta['rv_method']}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_std, _ = fit_har_ols(splits_har, per_cfg)
        fit_log, _ = fit_log_har_ols(splits_loghar, per_cfg)
        fit_lev    = None
        if splits_levhar is not None:
            fit_lev, _ = fit_levhar_ols(splits_levhar, per_cfg)

    test_idx = splits_har["test"].index
    print(f"  rolling refits ({len(test_idx)} days × 3 models)...")
    roll_std = rolling_window_predict(df_har, test_idx, per_cfg)
    roll_log = rolling_window_predict(df_loghar, test_idx, per_cfg,
                                      target_col="log_RV",
                                      feature_cols=["log_RV_d", "log_RV_w", "log_RV_m"],
                                      back_transform=np.exp)
    roll_lev = rolling_window_predict(df_levhar, test_idx, per_cfg,
                                      target_col="RV",
                                      feature_cols=["RV_d", "RV_w", "RV_m", "lev_d"]) \
               if df_levhar is not None else pd.Series(dtype=float)

    train_mean = float(splits_har["train"]["RV"].mean())

    def _roll_m(splits_src, preds):
        if preds.empty:
            return {"r2": float("nan"), "rmse": float("nan"), "mae": float("nan"), "n": 0}
        y = splits_src["test"].loc[preds.index, "RV"].values
        return eval_split(y, preds.values)

    # Fallback empty metrics dict for missing LevHAR
    _nan_m = {"r2": float("nan"), "rmse": float("nan"), "mae": float("nan"), "n": 0}
    lev_split_m = (fit_lev.diagnostics["split_metrics"] if fit_lev
                   else {s: _nan_m for s in ("train", "val", "test")})

    metrics = {
        **{f"std_{k}": v for k, v in fit_std.diagnostics["split_metrics"].items()},
        **{f"log_{k}": v for k, v in fit_log.diagnostics["split_metrics"].items()},
        **{f"lev_{k}": v for k, v in lev_split_m.items()},
        "roll_std_test": _roll_m(splits_har,    roll_std),
        "roll_log_test": _roll_m(splits_loghar, roll_log),
        "roll_lev_test": _roll_m(splits_levhar if splits_levhar else splits_har, roll_lev),
    }

    print(f"  std  test R²={metrics['std_test']['r2']:.4f}  "
          f"log={metrics['log_test']['r2']:.4f}  "
          f"lev={metrics['lev_test'].get('r2', float('nan')):.4f}")
    print(f"  roll_std={metrics['roll_std_test']['r2']:.4f}  "
          f"roll_log={metrics['roll_log_test']['r2']:.4f}  "
          f"roll_lev={metrics['roll_lev_test'].get('r2', float('nan')):.4f}")

    return {
        "name":          name,
        "rv_method":     equity_meta["rv_method"],
        "splits_har":    splits_har,
        "splits_loghar": splits_loghar,
        "splits_levhar": splits_levhar,
        "fit_std":       fit_std,
        "fit_log":       fit_log,
        "fit_lev":       fit_lev,
        "roll_std":      roll_std,
        "roll_log":      roll_log,
        "roll_lev":      roll_lev,
        "params_std":    fit_std.params,
        "params_log":    fit_log.params,
        "params_lev":    fit_lev.params if fit_lev else None,
        "train_mean":    train_mean,
        "metrics":       metrics,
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
    ax1.set(title=f"{name} — {fit.name} (full sample)", ylabel="vol (%, √RV)")
    ax1.legend(fontsize=7)
    mask_t = fit.split_labels == "test"
    ax2.plot(fit.index[mask_t], vol_a[mask_t], color="grey", lw=0.9, alpha=0.8, label="actual")
    ax2.plot(fit.index[mask_t], vol_f[mask_t], color=_SPLIT_COLORS["test"], lw=0.9, label="predicted (test)")
    ax2.set(title="Test period", ylabel="vol (%, √RV)", xlabel="date")
    ax2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(subdir / f"{_safe(name)}.png", dpi=100)
    plt.close(fig)


def _save_rolling_panel(name, test_idx, splits_rv, fit_static, roll_preds, config, subdir, color) -> None:
    vol_a = np.sqrt(np.clip(splits_rv["test"]["RV"].values, 0, None))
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

def build_composite(results: Dict, model_key: str, splits_key: str) -> Optional[pd.DataFrame]:
    actual_frames, pred_frames = [], []
    for res in results.values():
        splits = res.get(splits_key)
        if splits is None:
            continue
        train_mean   = res["train_mean"]
        test_idx     = splits["test"].index
        norm         = 1.0 / max(train_mean, 1e-10)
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

def build_metrics_df(results: Dict) -> pd.DataFrame:
    """Build the full per-equity results table.

    Columns:
      rv_estimator
      {std|log|lev}_{train|val|test}_{r2|rmse|mae|n}   — all static model splits
      roll_{std|log|lev}_test_{r2|rmse|mae|n}           — rolling model test metrics
      {std|log|lev}_beta0[_sig]                         — intercept + significance
      {std|log|lev}_beta_RVd[_sig]                      — daily lag coef + sig
      {std|log|lev}_beta_RVw[_sig]                      — weekly lag coef + sig
      {std|log|lev}_beta_RVm[_sig]                      — monthly lag coef + sig
      lev_beta_lev[_sig]                                — leverage coef + sig (LevHAR only)
    """
    rows = []
    for name, res in results.items():
        m = res["metrics"]
        row: dict = {
            "equity":       name,
            "rv_estimator": "Garman-Klass" if res.get("rv_method") == "garman_klass"
                            else "Squared Returns",
        }

        for model in ("std", "log", "lev"):
            for split in ("train", "val", "test"):
                key = f"{model}_{split}"
                for metric in ("r2", "rmse", "mae", "n"):
                    row[f"{model}_{split}_{metric}"] = m.get(key, {}).get(metric, float("nan"))
        for roll in ("roll_std_test", "roll_log_test", "roll_lev_test"):
            for metric in ("r2", "rmse", "mae", "n"):
                row[f"{roll}_{metric}"] = m.get(roll, {}).get(metric, float("nan"))

        row.update(_coefs_to_dict(res.get("params_std"), "std", _STD_RENAMES))
        row.update(_coefs_to_dict(res.get("params_log"), "log", _LOG_RENAMES))
        row.update(_coefs_to_dict(res.get("params_lev"), "lev", _LEV_RENAMES))

        rows.append(row)

    return pd.DataFrame(rows).set_index("equity")


def print_equity_report(results: Dict) -> None:
    """Print per-equity coefficient and performance table to terminal.

    One section per model (Standard HAR / Log-HAR / LevHAR).
    Each equity row shows: estimator, Test R², Rolling R², Test RMSE, Rolling RMSE,
    β_RVd, β_RVw, β_RVm (β_lev for LevHAR) — all from the static (train-period) fit.
    """
    models = [
        ("std", "Standard HAR", "roll_std_test", _STD_RENAMES),
        ("log", "Log-HAR",      "roll_log_test", _LOG_RENAMES),
        ("lev", "LevHAR",       "roll_lev_test", _LEV_RENAMES),
    ]
    # reverse rename map for looking up internal param key from friendly name
    _inv = {
        "std": {v: k for k, v in _STD_RENAMES.items()},
        "log": {v: k for k, v in _LOG_RENAMES.items()},
        "lev": {v: k for k, v in _LEV_RENAMES.items()},
    }

    for model_prefix, model_label, roll_m_key, renames in models:
        w = 108 if model_prefix != "lev" else 122
        print(f"\n{'─'*w}")
        print(f"  {model_label}")
        print(f"{'─'*w}")
        cols = (f"{'Equity':<42} {'Estimator':<16} "
                f"{'Test R²':>8} {'Roll R²':>8} {'RMSE-s':>8} {'RMSE-r':>8}  "
                f"{'β_RVd':<12} {'β_RVw':<12} {'β_RVm':<12}")
        if model_prefix == "lev":
            cols += "  β_lev"
        print(cols)
        print(f"{'─'*w}")

        inv = _inv[model_prefix]

        for name, res in results.items():
            m      = res["metrics"]
            params = res.get(f"params_{model_prefix}") or {}
            est    = "GK" if res.get("rv_method") == "garman_klass" else "Sq.Ret"

            test_r2   = m.get(f"{model_prefix}_test", {}).get("r2",   float("nan"))
            test_rmse = m.get(f"{model_prefix}_test", {}).get("rmse", float("nan"))
            roll_r2   = m.get(roll_m_key,             {}).get("r2",   float("nan"))
            roll_rmse = m.get(roll_m_key,             {}).get("rmse", float("nan"))

            def _fmt(friendly: str) -> str:
                ikey = inv.get(friendly)
                if ikey is None or ikey not in params:
                    return "—           "
                p = params[ikey]
                stars = _sig_stars(p.get("pvalue", float("nan")))
                return f"{p['mean']:+.4f}{stars}"

            line = (f"{name[:41]:<42} {est:<16} "
                    f"{test_r2:8.4f} {roll_r2:8.4f} {test_rmse:8.4f} {roll_rmse:8.4f}  "
                    f"{_fmt('beta_RVd'):<12} {_fmt('beta_RVw'):<12} {_fmt('beta_RVm'):<12}")
            if model_prefix == "lev":
                line += f"  {_fmt('beta_lev')}"
            print(line)

    print("\n  *** p<0.001  ** p<0.01  * p<0.05  "
          "| metrics in percent² | coefficients from static (train-period) fit only")

    # cross-equity summary
    df = build_metrics_df(results)
    print(f"\n{'─'*60}")
    print("  Cross-equity medians — test period:")
    print(f"{'─'*60}")
    for col, label in [
        ("std_test_r2",      "Static  Standard HAR  R²"),
        ("log_test_r2",      "Static  Log-HAR        R²"),
        ("lev_test_r2",      "Static  LevHAR         R²"),
        ("roll_std_test_r2", "Rolling Standard HAR  R²"),
        ("roll_log_test_r2", "Rolling Log-HAR        R²"),
        ("roll_lev_test_r2", "Rolling LevHAR         R²"),
    ]:
        s = df[col].dropna()
        print(f"  {label}: median={s.median():.4f}  "
              f"range [{s.min():.3f}, {s.max():.3f}]  n={len(s)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-equity HAR-RV platform (Standard / Log-HAR / LevHAR, static + rolling)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python har_multi.py                              # run analysis, print report\n"
            f"  python har_multi.py --save-csv                  # save to {_DEFAULT_CSV}\n"
            "  python har_multi.py --save-csv my_results.csv   # save to custom path"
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
    print(f"Found {len(registry)} equities\n")

    results: Dict[str, Any] = {}

    for i, (name, equity_meta) in enumerate(registry.items(), 1):
        print(f"[{i:2d}/{len(registry)}] {name}")
        res = run_equity(name, equity_meta, CONFIG)
        if res is None:
            continue

        _save_static_panel(name, res["fit_std"], out_dir / "static")
        _save_static_panel(name, res["fit_log"], out_dir / "loghar")
        if res["fit_lev"]:
            _save_static_panel(name, res["fit_lev"], out_dir / "levhar")

        ti = res["splits_har"]["test"].index
        _save_rolling_panel(name, ti, res["splits_har"],    res["fit_std"], res["roll_std"],
                            CONFIG, out_dir / "rolling_std", "C3")
        _save_rolling_panel(name, ti, res["splits_loghar"], res["fit_log"], res["roll_log"],
                            CONFIG, out_dir / "rolling_log", "C6")
        if res["splits_levhar"] and not res["roll_lev"].empty:
            _save_rolling_panel(name, ti, res["splits_levhar"], res["fit_lev"], res["roll_lev"],
                                CONFIG, out_dir / "rolling_lev", "C8")

        results[name] = res

    print(f"\n=== Processed {len(results)}/{len(registry)} equities ===")

    # --- composite plots ---
    composite_specs = [
        ("fit_std",  "splits_har",    "Composite Standard HAR (static)",  "C1",  "composite_std_static.png"),
        ("fit_log",  "splits_loghar", "Composite Log-HAR (static)",        "C4",  "composite_log_static.png"),
        ("fit_lev",  "splits_levhar", "Composite LevHAR (static)",         "C5",  "composite_lev_static.png"),
        ("roll_std", "splits_har",    "Composite Standard HAR (rolling)",  "C3",  "composite_std_rolling.png"),
        ("roll_log", "splits_loghar", "Composite Log-HAR (rolling)",       "C6",  "composite_log_rolling.png"),
        ("roll_lev", "splits_levhar", "Composite LevHAR (rolling)",        "C8",  "composite_lev_rolling.png"),
    ]
    print("\nBuilding composite plots...")
    for model_key, splits_key, title, color, fname in composite_specs:
        comp = build_composite(results, model_key, splits_key)
        if comp is not None:
            save_composite_plot(comp, title, color, out_dir / fname)
            cm = eval_split(comp["actual"].values, comp["predicted"].values)
            print(f"  {fname:44s}  R²={cm['r2']:.4f}  RMSE={cm['rmse']:.4f}")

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
        print(f"  python har_multi.py --save-csv")
        print(f"  python har_multi.py --save-csv /path/to/my_report.csv")

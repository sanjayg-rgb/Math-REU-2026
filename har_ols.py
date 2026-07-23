"""
Multi-equity OLS volatility platform — Standard HAR, Log-HAR, LevHAR.

All three models use statsmodels OLS with Newey-West HAC standard errors.
A rolling-window walk-forward refit is also run for each model selected.

Models:
  standard  — Corsi (2009)         RV  ~ β₀ + β_D·RV_d + β_W·RV_w + β_M·RV_m
  loghar    — Corsi (2009)         log(RV) ~ log(RV_d), log(RV_w), log(RV_m); back-transformed
  levhar    — Corsi & Renò (2012)  RV  ~ standard HAR + β_L·lev_d  (lev_d ≤ 0)

Significance stars on HAC p-values: *** p<0.001  ** p<0.01  * p<0.05

Usage:
    python har_ols.py                           # all three models, all equities
    python har_ols.py --model standard          # standard HAR only
    python har_ols.py --model loghar levhar     # two-model subset
    python har_ols.py --save-xlsx               # save metrics to Excel
"""

from __future__ import annotations

import argparse
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from har_utils import (
    DEFAULT_CONFIG,
    load_data, compute_rv,
    build_har_features,
    build_log_har_features,
    build_levhar_features,
    _check_no_lookahead,
    split_har_data,
    fit_har_ols,
    fit_log_har_ols,
    fit_levhar_ols,
    rolling_window_predict,
    eval_split,
    HARFit,
    _SPLIT_COLORS, _SPLIT_NAMES,
)

CONFIG: Dict[str, Any] = {
    **DEFAULT_CONFIG,
    "data_path":   "/Users/sanjaygopalakrishnan/Downloads/Equities Index Catalogue –  26 years.xlsx",
    "skip_sheets": ["Table of Contents"],
    "min_rows":    500,
    # OLS rolling window must be larger than ML models' 90-day window.
    # RV_m (22-day average) has nearly zero within-window variation in 90 days,
    # causing β_RVm to flip negative ~70% of the time and destroying rolling R².
    # 252 days (~1 year) gives enough volatility-cycle variation to identify all
    # three HAR lags stably. ML models (Ridge/Lasso) are immune via regularisation.
    "rolling_window_ols": 252,
    "out_dir":     "./har_output_ols",
}

_DEFAULT_XLSX = "./har_output_ols/ols_metrics_summary.xlsx"
ALL_MODELS: Set[str] = {"standard", "loghar", "levhar"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sig(p: float) -> str:
    if np.isnan(p): return "n/a"
    if p < 0.001:   return "***"
    if p < 0.01:    return "**"
    if p < 0.05:    return "*"
    return ""


def _safe(name: str) -> str:
    return re.sub(r"[^\w]", "_", name)[:60]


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
# Single-equity pipeline
# ---------------------------------------------------------------------------

def run_equity(
    name: str,
    equity_meta: Dict[str, Any],
    config: Dict[str, Any],
    models: Set[str],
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

    rv    = compute_rv(df, per_cfg)
    close = df["Close"]

    # always build standard features (used by standard + levhar fallback)
    df_har = build_har_features(rv)
    if len(df_har) < config["min_rows"]:
        print(f"  SKIP -- only {len(df_har)} usable rows")
        return None

    _check_no_lookahead(rv, df_har, n_checks=3)
    splits_std = split_har_data(df_har, per_cfg)

    n = {k: len(v) for k, v in splits_std.items()}
    print(f"  rows={len(df_har)}  train={n['train']}  val={n['val']}  "
          f"test={n['test']}  rv={equity_meta['rv_method']}")

    res: Dict[str, Any] = {
        "name":      name,
        "rv_method": equity_meta["rv_method"],
        "metrics":   {},
    }

    # Rolling OLS uses a longer window than ML models; see CONFIG["rolling_window_ols"].
    ols_roll_cfg = {**per_cfg, "rolling_window": config.get("rolling_window_ols", 252)}

    # ── Standard HAR ──────────────────────────────────────────────────────────
    if "standard" in models:
        print("  [standard] fitting OLS + HAC...", end=" ", flush=True)
        fit_std, _ = fit_har_ols(splits_std, per_cfg)
        hac = fit_std.diagnostics["hac_maxlags"]
        beta_sum = sum(fit_std.params[k]["mean"] for k in ("RV_d", "RV_w", "RV_m"))
        print(f"done  hac_lags={hac}  Σβ={beta_sum:.4f}")

        test_idx = splits_std["test"].index
        w_ols = ols_roll_cfg["rolling_window"]
        print(f"  [standard] rolling ({len(test_idx)} windows, w={w_ols})...", end=" ", flush=True)
        roll_std = rolling_window_predict(df_har, test_idx, ols_roll_cfg)
        print("done")

        for split, m in fit_std.diagnostics["split_metrics"].items():
            res["metrics"][f"standard_{split}"] = m
        y_r = splits_std["test"].loc[roll_std.index, "RV"].values
        res["metrics"]["roll_standard_test"] = eval_split(y_r, roll_std.values)

        res["fit_std"]    = fit_std
        res["roll_std"]   = roll_std
        res["splits_std"] = splits_std

    # ── Log-HAR ───────────────────────────────────────────────────────────────
    if "loghar" in models:
        df_log     = build_log_har_features(rv)
        splits_log = split_har_data(df_log, per_cfg)

        print("  [loghar]   fitting OLS + HAC...", end=" ", flush=True)
        fit_log, _ = fit_log_har_ols(splits_log, per_cfg)
        hac = fit_log.diagnostics["hac_maxlags"]
        print(f"done  hac_lags={hac}")

        test_idx_l = splits_log["test"].index
        print(f"  [loghar]   rolling ({len(test_idx_l)} windows, w={ols_roll_cfg['rolling_window']})...", end=" ", flush=True)
        roll_log = rolling_window_predict(
            df_log, test_idx_l, ols_roll_cfg,
            target_col="log_RV",
            feature_cols=["log_RV_d", "log_RV_w", "log_RV_m"],
            back_transform=np.exp,
        )
        print("done")

        for split, m in fit_log.diagnostics["split_metrics"].items():
            res["metrics"][f"loghar_{split}"] = m
        y_r = splits_log["test"].loc[roll_log.index, "RV"].values
        res["metrics"]["roll_loghar_test"] = eval_split(y_r, roll_log.values)

        res["fit_log"]    = fit_log
        res["roll_log"]   = roll_log
        res["splits_log"] = splits_log

    # ── LevHAR ────────────────────────────────────────────────────────────────
    if "levhar" in models:
        df_lev     = build_levhar_features(rv, close)
        splits_lev = split_har_data(df_lev, per_cfg)

        print("  [levhar]   fitting OLS + HAC...", end=" ", flush=True)
        fit_lev, _ = fit_levhar_ols(splits_lev, per_cfg)
        hac = fit_lev.diagnostics["hac_maxlags"]
        lev_coef = fit_lev.params.get("lev_d", {}).get("mean", float("nan"))
        lev_sig  = _sig(fit_lev.params.get("lev_d", {}).get("pvalue", float("nan")))
        print(f"done  hac_lags={hac}  β_lev={lev_coef:.4f}{lev_sig}")

        test_idx_v = splits_lev["test"].index
        print(f"  [levhar]   rolling ({len(test_idx_v)} windows, w={ols_roll_cfg['rolling_window']})...", end=" ", flush=True)
        roll_lev = rolling_window_predict(
            df_lev, test_idx_v, ols_roll_cfg,
            target_col="RV",
            feature_cols=["RV_d", "RV_w", "RV_m", "lev_d"],
        )
        print("done")

        for split, m in fit_lev.diagnostics["split_metrics"].items():
            res["metrics"][f"levhar_{split}"] = m
        y_r = splits_lev["test"].loc[roll_lev.index, "RV"].values
        res["metrics"]["roll_levhar_test"] = eval_split(y_r, roll_lev.values)

        res["fit_lev"]    = fit_lev
        res["roll_lev"]   = roll_lev
        res["splits_lev"] = splits_lev

    # ── Summary line ──────────────────────────────────────────────────────────
    summary_parts = []
    for tag, key in [("std", "standard"), ("log", "loghar"), ("lev", "levhar")]:
        if f"{key}_test" in res["metrics"]:
            r2 = res["metrics"][f"{key}_test"]["r2"]
            summary_parts.append(f"R2_{tag}={r2:.4f}")
    print(f"  → {' | '.join(summary_parts)}")

    return res


# ---------------------------------------------------------------------------
# Per-equity plots
# ---------------------------------------------------------------------------

def _save_ols_panel(name: str, fit: HARFit, model_label: str, subdir: Path) -> None:
    vol_a = np.sqrt(np.clip(fit.rv_actual, 0, None))
    vol_f = np.sqrt(np.clip(fit.rv_fitted, 0, None))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7))
    ax1.plot(fit.index, vol_a, color="grey", lw=0.5, alpha=0.7, label="actual")
    for split, color in _SPLIT_COLORS.items():
        mask = fit.split_labels == split
        ax1.plot(fit.index[mask], vol_f[mask], color=color, lw=0.9,
                 label=f"fitted -- {_SPLIT_NAMES[split]}")
    ax1.set(title=f"{name} -- {model_label}", ylabel="vol (%, sqrt(RV))")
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


def _save_rolling_panel(
    name, test_idx, splits, fit_obj, roll_preds, model_label, config, subdir
):
    vol_a  = np.sqrt(np.clip(splits["test"]["RV"].values, 0, None))
    mask_t = fit_obj.split_labels == "test"
    vol_s  = np.sqrt(np.clip(fit_obj.rv_fitted[mask_t], 0, None))
    vol_r  = np.sqrt(np.clip(roll_preds.reindex(test_idx).values, 0, None))
    w = config["rolling_window"]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(test_idx, vol_a, color="grey", lw=0.8, alpha=0.7, label="actual")
    ax.plot(test_idx, vol_s, color="C1",   lw=0.9, label="static fitted")
    ax.plot(test_idx, vol_r, color="C4",   lw=0.9, label=f"rolling {model_label} (w={w})")
    ax.set(title=f"{name} -- rolling {model_label} test period",
           ylabel="vol (%, sqrt(RV))", xlabel="date")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(subdir / f"{_safe(name)}.png", dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Composite plot helpers
# ---------------------------------------------------------------------------

def _build_composite(results: Dict, fit_key: str, roll_key: str,
                     splits_key: str) -> Optional[pd.DataFrame]:
    actual_frames, pred_frames = [], []
    for res in results.values():
        if fit_key not in res:
            continue
        splits     = res[splits_key]
        train_mean = float(splits["train"]["RV"].mean())
        test_idx   = splits["test"].index
        norm       = 1.0 / max(train_mean, 1e-10)
        fit_obj    = res[fit_key]
        roll_preds = res[roll_key]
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


def _build_composite_rolling(results: Dict, roll_key: str,
                              splits_key: str) -> Optional[pd.DataFrame]:
    actual_frames, pred_frames = [], []
    for res in results.values():
        if roll_key not in res:
            continue
        splits     = res[splits_key]
        train_mean = float(splits["train"]["RV"].mean())
        test_idx   = splits["test"].index
        norm       = 1.0 / max(train_mean, 1e-10)
        roll_preds = res[roll_key]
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
# Metrics DataFrame
# ---------------------------------------------------------------------------

def build_metrics_df(results: Dict, models: Set[str]) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        m   = res["metrics"]
        row: Dict[str, Any] = {
            "equity":       name,
            "rv_estimator": "Garman-Klass" if res["rv_method"] == "garman_klass"
                            else "Squared Returns",
        }

        if "standard" in models and "fit_std" in res:
            p = res["fit_std"].params
            row["std_hac_lags"] = res["fit_std"].diagnostics["hac_maxlags"]
            for coef in ("const", "RV_d", "RV_w", "RV_m"):
                row[f"std_beta_{coef}"]     = p.get(coef, {}).get("mean",   float("nan"))
                row[f"std_beta_{coef}_sig"] = _sig(p.get(coef, {}).get("pvalue", float("nan")))
            for split in ("train", "val", "test"):
                for metric in ("r2", "rmse", "mae", "n"):
                    row[f"standard_{split}_{metric}"] = m.get(f"standard_{split}", {}).get(metric, float("nan"))
            for metric in ("r2", "rmse", "mae"):
                row[f"roll_standard_test_{metric}"] = m.get("roll_standard_test", {}).get(metric, float("nan"))

        if "loghar" in models and "fit_log" in res:
            p = res["fit_log"].params
            row["log_hac_lags"] = res["fit_log"].diagnostics["hac_maxlags"]
            for coef in ("const", "log_RV_d", "log_RV_w", "log_RV_m"):
                row[f"log_beta_{coef}"]     = p.get(coef, {}).get("mean",   float("nan"))
                row[f"log_beta_{coef}_sig"] = _sig(p.get(coef, {}).get("pvalue", float("nan")))
            for split in ("train", "val", "test"):
                for metric in ("r2", "rmse", "mae", "n"):
                    row[f"loghar_{split}_{metric}"] = m.get(f"loghar_{split}", {}).get(metric, float("nan"))
            for metric in ("r2", "rmse", "mae"):
                row[f"roll_loghar_test_{metric}"] = m.get("roll_loghar_test", {}).get(metric, float("nan"))

        if "levhar" in models and "fit_lev" in res:
            p = res["fit_lev"].params
            row["lev_hac_lags"] = res["fit_lev"].diagnostics["hac_maxlags"]
            for coef in ("const", "RV_d", "RV_w", "RV_m", "lev_d"):
                row[f"lev_beta_{coef}"]     = p.get(coef, {}).get("mean",   float("nan"))
                row[f"lev_beta_{coef}_sig"] = _sig(p.get(coef, {}).get("pvalue", float("nan")))
            for split in ("train", "val", "test"):
                for metric in ("r2", "rmse", "mae", "n"):
                    row[f"levhar_{split}_{metric}"] = m.get(f"levhar_{split}", {}).get(metric, float("nan"))
            for metric in ("r2", "rmse", "mae"):
                row[f"roll_levhar_test_{metric}"] = m.get("roll_levhar_test", {}).get(metric, float("nan"))

        rows.append(row)
    return pd.DataFrame(rows).set_index("equity")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_equity_report(results: Dict, models: Set[str]) -> None:
    model_cols = {
        "standard": ("standard_test", "roll_standard_test"),
        "loghar":   ("loghar_test",   "roll_loghar_test"),
        "levhar":   ("levhar_test",   "roll_levhar_test"),
    }

    for model, (stat_key, roll_key) in model_cols.items():
        if model not in models:
            continue

        label_map = {
            "standard": "HAR-Standard OLS (HAC)",
            "loghar":   "HAR-LogHAR OLS (HAC)",
            "levhar":   "HAR-LevHAR OLS (HAC)",
        }
        print(f"\n{'--'*55}")
        print(f"  {label_map[model]}")
        print(f"{'--'*55}")

        if model == "levhar":
            print(f"{'Equity':<42} {'Est':>8} {'TestR2':>8} {'RollR2':>8} "
                  f"{'RMSE-s':>8} {'RMSE-r':>8}  {'β_lev_d':>9} {'sig':>5}")
        else:
            print(f"{'Equity':<42} {'Est':>8} {'TestR2':>8} {'RollR2':>8} "
                  f"{'RMSE-s':>8} {'RMSE-r':>8}  "
                  f"{'β_d':>8} {'β_w':>8} {'β_m':>8}")
        print(f"{'--'*55}")

        r2_list: list = []
        for name, res in results.items():
            m   = res["metrics"]
            est = "GK" if res["rv_method"] == "garman_klass" else "Sq"
            r2_s = m.get(stat_key, {}).get("r2",   float("nan"))
            r2_r = m.get(roll_key, {}).get("r2",   float("nan"))
            rm_s = m.get(stat_key, {}).get("rmse", float("nan"))
            rm_r = m.get(roll_key, {}).get("rmse", float("nan"))
            r2_list.append(r2_s)

            if model == "levhar" and "fit_lev" in res:
                p   = res["fit_lev"].params
                b_l = p.get("lev_d", {}).get("mean",   float("nan"))
                s_l = _sig(p.get("lev_d", {}).get("pvalue", float("nan")))
                print(f"{name[:41]:<42} {est:>8} {r2_s:8.4f} {r2_r:8.4f} "
                      f"{rm_s:8.4f} {rm_r:8.4f}  {b_l:9.4f} {s_l:>5}")
            elif model == "standard" and "fit_std" in res:
                p  = res["fit_std"].params
                bd = p.get("RV_d", {}).get("mean", float("nan"))
                bw = p.get("RV_w", {}).get("mean", float("nan"))
                bm = p.get("RV_m", {}).get("mean", float("nan"))
                print(f"{name[:41]:<42} {est:>8} {r2_s:8.4f} {r2_r:8.4f} "
                      f"{rm_s:8.4f} {rm_r:8.4f}  {bd:8.4f} {bw:8.4f} {bm:8.4f}")
            elif model == "loghar" and "fit_log" in res:
                p  = res["fit_log"].params
                bd = p.get("log_RV_d", {}).get("mean", float("nan"))
                bw = p.get("log_RV_w", {}).get("mean", float("nan"))
                bm = p.get("log_RV_m", {}).get("mean", float("nan"))
                print(f"{name[:41]:<42} {est:>8} {r2_s:8.4f} {r2_r:8.4f} "
                      f"{rm_s:8.4f} {rm_r:8.4f}  {bd:8.4f} {bw:8.4f} {bm:8.4f}")
            else:
                print(f"{name[:41]:<42} {est:>8} {r2_s:8.4f} {r2_r:8.4f} "
                      f"{rm_s:8.4f} {rm_r:8.4f}")

        valid = [x for x in r2_list if not np.isnan(x)]
        if valid:
            print(f"\n  Cross-equity test R2: median={np.median(valid):.4f}  "
                  f"range [{min(valid):.3f}, {max(valid):.3f}]  n={len(valid)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Multi-equity HAR OLS platform (Standard / Log-HAR / LevHAR)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python har_ols.py                         # all three models\n"
            "  python har_ols.py --model standard        # standard only\n"
            "  python har_ols.py --model loghar levhar   # two-model subset\n"
            "  python har_ols.py --save-xlsx             # save metrics to Excel\n"
            "  python har_ols.py --save-xlsx /path/to/ols.xlsx\n"
        ),
    )
    parser.add_argument(
        "--model", nargs="+", choices=["all", "standard", "loghar", "levhar"],
        default=["all"],
        help="Which OLS models to run (default: all three)",
    )
    parser.add_argument("--save-xlsx", nargs="?", const=_DEFAULT_XLSX, metavar="PATH",
                        help=f"Export metrics to Excel (default: {_DEFAULT_XLSX})")
    args = parser.parse_args()

    if "all" in args.model:
        models_to_run = ALL_MODELS
    else:
        models_to_run = set(args.model)

    out_dir = Path(CONFIG["out_dir"])
    subdirs = {}
    for m in models_to_run:
        for kind in ("static", "rolling"):
            d = out_dir / m / kind
            d.mkdir(parents=True, exist_ok=True)
            subdirs[(m, kind)] = d

    print(f"Models: {sorted(models_to_run)}")
    print("Building equity registry...")
    registry = build_registry(CONFIG)
    print(f"Found {len(registry)} equities.\n")

    results: Dict[str, Any] = {}
    for i, (name, meta) in enumerate(registry.items(), 1):
        print(f"[{i:02d}/{len(registry)}] {name}")
        res = run_equity(name, meta, CONFIG, models_to_run)
        if res is None:
            continue
        results[name] = res

        if "standard" in models_to_run and "fit_std" in res:
            _save_ols_panel(name, res["fit_std"], "Standard HAR OLS",
                            subdirs[("standard", "static")])
            _save_rolling_panel(
                name, res["splits_std"]["test"].index,
                res["splits_std"], res["fit_std"], res["roll_std"],
                "Standard HAR", CONFIG, subdirs[("standard", "rolling")],
            )
        if "loghar" in models_to_run and "fit_log" in res:
            _save_ols_panel(name, res["fit_log"], "Log-HAR OLS",
                            subdirs[("loghar", "static")])
            _save_rolling_panel(
                name, res["splits_log"]["test"].index,
                res["splits_log"], res["fit_log"], res["roll_log"],
                "Log-HAR", CONFIG, subdirs[("loghar", "rolling")],
            )
        if "levhar" in models_to_run and "fit_lev" in res:
            _save_ols_panel(name, res["fit_lev"], "LevHAR OLS",
                            subdirs[("levhar", "static")])
            _save_rolling_panel(
                name, res["splits_lev"]["test"].index,
                res["splits_lev"], res["fit_lev"], res["roll_lev"],
                "LevHAR", CONFIG, subdirs[("levhar", "rolling")],
            )

    if not results:
        print("No equities processed.")
    else:
        print_equity_report(results, models_to_run)

        # composite plots per active model
        model_plot_cfg = {
            "standard": ("fit_std",  "roll_std",  "splits_std", "Standard HAR OLS", "C0"),
            "loghar":   ("fit_log",  "roll_log",  "splits_log", "Log-HAR OLS",      "C1"),
            "levhar":   ("fit_lev",  "roll_lev",  "splits_lev", "LevHAR OLS",       "C2"),
        }
        for model, (fk, rk, sk, title, color) in model_plot_cfg.items():
            if model not in models_to_run:
                continue
            comp_s = _build_composite(results, fk, rk, sk)
            comp_r = _build_composite_rolling(results, rk, sk)
            if comp_s is not None:
                save_composite_plot(comp_s, f"Composite {title} (static)",
                                    color, out_dir / f"composite_{model}_static.png")
            if comp_r is not None:
                save_composite_plot(comp_r, f"Composite {title} (rolling)",
                                    color, out_dir / f"composite_{model}_rolling.png")

        if args.save_xlsx:
            xlsx_path = args.save_xlsx
            build_metrics_df(results, models_to_run).to_excel(xlsx_path, index=True)
            print(f"\nSaved: {xlsx_path}")
        else:
            print(f"\nTip: python har_ols.py --save-xlsx  to export metrics to Excel.")

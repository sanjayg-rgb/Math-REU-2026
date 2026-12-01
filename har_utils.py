"""
Shared utilities for the HAR-RV model suite.

All pipeline stages live here: data loading, Garman-Klass RV (or squared-
return fallback), HAR feature construction, chronological splitting, OLS
fitting, rolling-window refit, metrics, reporting, and plotting. Driver
scripts (har_standard.py, har_rolling.py, har_variants.py, har_multi.py)
import from this module and supply a CONFIG dict to drive behaviour.

Models supported:
  Standard HAR  — Corsi (2009)          raw RV ~ RV_d, RV_w, RV_m
  Log-HAR       — Corsi (2009) variant  log(RV) ~ log(RV_d), log(RV_w), log(RV_m)
  LevHAR        — Corsi & Renò (2012)   raw RV ~ RV_d, RV_w, RV_m, lev_d
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: Dict[str, Any] = {
    # --- data source ---
    "data_path":      "/Users/sanjaygopalakrishnan/Downloads/Book2.xlsx",
    "sheet_name":     None,                # None → first sheet; str → named sheet
    "date_col":       "Exchange Date",
    "price_cols":     ["Open", "High", "Low", "Close"],
    "rv_method":      "garman_klass",      # "garman_klass" | "squared_returns"

    # --- chronological split ---
    "train_frac":     0.70,
    "val_frac":       0.10,

    # --- rolling-window refit ---
    "rolling_window": 90,                  # trailing trading days per refit (~1 quarter)
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(config: Dict[str, Any]) -> pd.DataFrame:
    """Load a Refinitiv/Eikon or Yahoo-Finance-style daily OHLC export.

    Supports multi-sheet Excel files via config["sheet_name"]. The header row
    is located by scanning for config["date_col"] in the first 50 rows, so
    Refinitiv exports with a metadata preamble and clean files are both handled.

    Returns a DataFrame indexed by date (ascending) with config["price_cols"].
    """
    path       = Path(config["data_path"])
    date_col   = config["date_col"]
    price_cols = config["price_cols"]
    sheet      = config.get("sheet_name") or 0   # None → first sheet

    if path.suffix.lower() in (".xlsx", ".xls"):
        raw = pd.read_excel(path, sheet_name=sheet, header=None)
    else:
        raw = pd.read_csv(path, header=None)

    header_row = 0
    for i in range(min(50, len(raw))):
        if str(raw.iloc[i, 0]).strip() == date_col:
            header_row = i
            break

    df = raw.iloc[header_row + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[header_row]]

    available = [c for c in price_cols if c in df.columns]
    df = df[[date_col] + available].copy()

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col])
    df = df.set_index(date_col).sort_index()

    n_dupes = int(df.index.duplicated(keep="last").sum())
    if n_dupes:
        print(f"  WARNING: {n_dupes} duplicate date(s), keeping last")
        df = df[~df.index.duplicated(keep="last")]

    for col in available:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", "", regex=False), errors="coerce"
        )

    n_before = len(df)
    df = df.dropna(subset=available)
    if n_before - len(df):
        print(f"  WARNING: dropped {n_before - len(df)} row(s) with unparseable values")

    if "High" in df.columns and "Low" in df.columns:
        bad_hl = df["High"] < df["Low"]
        if bad_hl.any():
            print(f"  WARNING: dropping {int(bad_hl.sum())} row(s) where High < Low")
            df = df[~bad_hl]

    assert df.index.is_monotonic_increasing
    return df[available]


# ---------------------------------------------------------------------------
# Realized-variance proxy
# ---------------------------------------------------------------------------

def garman_klass_rv(df: pd.DataFrame) -> pd.Series:
    """Garman-Klass (1980) daily RV estimator in percent² units."""
    log_hl = np.log(df["High"] / df["Low"]) * 100
    log_co = np.log(df["Close"] / df["Open"]) * 100
    rv = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
    n_neg = int((rv < 0).sum())
    if n_neg:
        print(f"  NOTE: {n_neg} slightly negative GK values; clipped only at plot time")
    return rv.rename("RV")


def squared_return_rv(df: pd.DataFrame) -> pd.Series:
    """Squared close-to-close log return as RV proxy (Close-only fallback)."""
    log_ret = np.log(df["Close"] / df["Close"].shift(1)) * 100
    return (log_ret ** 2).rename("RV")


def compute_rv(df: pd.DataFrame, config: Dict[str, Any]) -> pd.Series:
    """Dispatch to Garman-Klass or squared-return based on config["rv_method"]."""
    if config.get("rv_method", "garman_klass") == "garman_klass":
        return garman_klass_rv(df)
    return squared_return_rv(df)


# ---------------------------------------------------------------------------
# Standard HAR feature construction
# ---------------------------------------------------------------------------

def build_har_features(rv: pd.Series) -> pd.DataFrame:
    """Standard Corsi (2009) regressors: lagged daily/weekly/monthly RV averages."""
    rv_d = rv.shift(1)
    rv_w = rv.shift(1).rolling(5).mean()
    rv_m = rv.shift(1).rolling(22).mean()
    return pd.concat({"RV": rv, "RV_d": rv_d, "RV_w": rv_w, "RV_m": rv_m}, axis=1).dropna()


def _check_no_lookahead(rv: pd.Series, df_har: pd.DataFrame, n_checks: int = 5) -> None:
    """Assert RV_d/RV_w/RV_m at each sampled row use only strictly past rv values."""
    rng    = np.random.default_rng(0)
    sample = rng.choice(len(df_har), size=min(n_checks, len(df_har)), replace=False)
    for i in sample:
        pos = rv.index.get_loc(df_har.index[i])
        assert np.isclose(df_har["RV_d"].iloc[i], rv.iloc[pos - 1])
        assert np.isclose(df_har["RV_w"].iloc[i], rv.iloc[pos - 5:pos].mean())
        assert np.isclose(df_har["RV_m"].iloc[i], rv.iloc[pos - 22:pos].mean())


# ---------------------------------------------------------------------------
# Log-HAR feature construction
# ---------------------------------------------------------------------------

def build_log_har_features(rv: pd.Series) -> pd.DataFrame:
    """Log-HAR features: log(RV) and its lagged daily/weekly/monthly averages.

    RV is clipped to 1e-8 before log() to handle the rare slightly-negative
    Garman-Klass values without dropping rows. The raw RV column is retained
    alongside the log features so that back-transformed metrics can be computed
    from the same DataFrame without a separate join.
    """
    log_rv   = np.log(rv.clip(lower=1e-8)).rename("log_RV")
    log_rv_d = log_rv.shift(1)
    log_rv_w = log_rv.shift(1).rolling(5).mean()
    log_rv_m = log_rv.shift(1).rolling(22).mean()
    return pd.concat(
        {"RV": rv, "log_RV": log_rv,
         "log_RV_d": log_rv_d, "log_RV_w": log_rv_w, "log_RV_m": log_rv_m},
        axis=1,
    ).dropna()


# ---------------------------------------------------------------------------
# LevHAR feature construction
# ---------------------------------------------------------------------------

def build_levhar_features(rv: pd.Series, close: pd.Series) -> pd.DataFrame:
    """LevHAR (Corsi & Renò 2012) features: standard HAR + lagged negative return.

    Leverage term lev_d = min(r_{t-1}, 0) where r_t = log(Close_t/Close_{t-1})×100.
    Non-positive by construction — zero on up-days, negative on down-days.
    Expected coefficient sign: negative (large negative return → higher future RV).
    """
    rv_d  = rv.shift(1)
    rv_w  = rv.shift(1).rolling(5).mean()
    rv_m  = rv.shift(1).rolling(22).mean()
    lev_d = (np.log(close / close.shift(1)) * 100).clip(upper=0).shift(1).rename("lev_d")
    return pd.concat(
        {"RV": rv, "RV_d": rv_d, "RV_w": rv_w, "RV_m": rv_m, "lev_d": lev_d},
        axis=1,
    ).dropna()


# ---------------------------------------------------------------------------
# Chronological split
# ---------------------------------------------------------------------------

def split_har_data(df_har: pd.DataFrame, config: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """Row-count-based 70/10/20 chronological split."""
    n       = len(df_har)
    n_train = int(np.floor(n * config["train_frac"]))
    n_val   = int(np.floor(n * config["val_frac"]))
    return {
        "train": df_har.iloc[:n_train],
        "val":   df_har.iloc[n_train : n_train + n_val],
        "test":  df_har.iloc[n_train + n_val :],
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = np.sum((y - yhat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1.0 - ss_res / ss_tot)

def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))

def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - yhat)))

def eval_split(y: np.ndarray, yhat: np.ndarray) -> Dict[str, float]:
    return {"r2": r2(y, yhat), "rmse": rmse(y, yhat), "mae": mae(y, yhat), "n": len(y)}


def adj_r2(r2_val: float, n: int, k: int) -> float:
    """Adjusted R²: penalises adding predictors that don't improve fit.
    k = number of predictors (not counting the intercept).
    Returns nan when degrees of freedom are exhausted (n <= k + 1).
    """
    if n <= k + 1:
        return float("nan")
    return 1.0 - (1.0 - r2_val) * (n - 1) / (n - k - 1)


# ---------------------------------------------------------------------------
# HARFit result container
# ---------------------------------------------------------------------------

@dataclass
class HARFit:
    name:         str
    index:        pd.Index
    rv_actual:    np.ndarray   # always raw RV scale (percent²)
    rv_fitted:    np.ndarray   # always raw RV scale (exp back-transformed for Log-HAR)
    resid:        np.ndarray
    split_labels: np.ndarray
    params:       dict
    diagnostics:  dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Model fitting — Standard HAR
# ---------------------------------------------------------------------------

def fit_har_ols(
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Tuple[HARFit, Any]:
    """OLS on raw RV. Training-only fit; fixed coefficients applied to val/test."""
    df_train = splits["train"]
    y_train  = df_train["RV"]
    X_train  = sm.add_constant(df_train[["RV_d", "RV_w", "RV_m"]])

    maxlags = int(np.floor(4 * (len(df_train) / 100) ** (2 / 9)))
    results  = sm.OLS(y_train, X_train).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    conf_int = results.conf_int(alpha=0.05)

    params = {
        name: {"mean": float(results.params[name]), "sd": float(results.bse[name]),
               "lower": float(conf_int.loc[name, 0]), "upper": float(conf_int.loc[name, 1]),
               "pvalue": float(results.pvalues[name])}
        for name in X_train.columns
    }

    all_y, all_yhat, all_labels, split_metrics = [], [], [], {}
    for label, df in splits.items():
        X    = sm.add_constant(df[["RV_d", "RV_w", "RV_m"]], has_constant="add")
        y    = df["RV"].values
        yhat = results.predict(X).values
        all_y.append(y); all_yhat.append(yhat)
        all_labels.extend([label] * len(y))
        m = eval_split(y, yhat)
        m["adj_r2"] = adj_r2(m["r2"], m["n"], k=3)
        split_metrics[label] = m

    return _make_har_fit(
        "Standard HAR-RV (Corsi 2009), OLS + Newey-West HAC",
        all_y, all_yhat, all_labels, splits, params, results, maxlags, split_metrics,
    )


# ---------------------------------------------------------------------------
# Model fitting — Log-HAR
# ---------------------------------------------------------------------------

def fit_log_har_ols(
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Tuple[HARFit, Any]:
    """OLS on log(RV). Predictions back-transformed via exp() for cross-model comparison.

    splits must contain columns: RV (raw), log_RV, log_RV_d, log_RV_w, log_RV_m.
    HARFit.rv_actual and .rv_fitted are both on the raw RV scale so the object
    plugs into the same plotting / metrics pipeline as standard HAR.
    Log-scale metrics are stored separately in diagnostics["log_split_metrics"].
    """
    df_train = splits["train"]
    y_train  = df_train["log_RV"]
    X_train  = sm.add_constant(df_train[["log_RV_d", "log_RV_w", "log_RV_m"]])

    maxlags = int(np.floor(4 * (len(df_train) / 100) ** (2 / 9)))
    results  = sm.OLS(y_train, X_train).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    conf_int = results.conf_int(alpha=0.05)

    params = {
        name: {"mean": float(results.params[name]), "sd": float(results.bse[name]),
               "lower": float(conf_int.loc[name, 0]), "upper": float(conf_int.loc[name, 1]),
               "pvalue": float(results.pvalues[name])}
        for name in X_train.columns
    }

    all_y, all_yhat, all_labels = [], [], []
    split_metrics: Dict[str, dict] = {}
    log_split_metrics: Dict[str, dict] = {}

    for label, df in splits.items():
        X        = sm.add_constant(df[["log_RV_d", "log_RV_w", "log_RV_m"]], has_constant="add")
        y_log    = df["log_RV"].values
        y_raw    = df["RV"].values
        yhat_log = results.predict(X).values
        yhat_raw = np.exp(yhat_log)
        all_y.append(y_raw); all_yhat.append(yhat_raw)
        all_labels.extend([label] * len(y_raw))
        m_raw = eval_split(y_raw, yhat_raw)
        m_raw["adj_r2"] = adj_r2(m_raw["r2"], m_raw["n"], k=3)
        split_metrics[label] = m_raw
        m_log = eval_split(y_log, yhat_log)
        m_log["adj_r2"] = adj_r2(m_log["r2"], m_log["n"], k=3)
        log_split_metrics[label] = m_log

    fit, _ = _make_har_fit(
        "Log-HAR (Corsi 2009 on log RV), OLS + Newey-West HAC",
        all_y, all_yhat, all_labels, splits, params, results, maxlags, split_metrics,
    )
    fit.diagnostics["log_split_metrics"] = log_split_metrics
    return fit, results


# ---------------------------------------------------------------------------
# Model fitting — LevHAR
# ---------------------------------------------------------------------------

def fit_levhar_ols(
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Tuple[HARFit, Any]:
    """OLS on raw RV with lagged negative-return leverage term (Corsi & Renò 2012).

    splits must contain columns: RV, RV_d, RV_w, RV_m, lev_d.
    Expected sign on lev_d coefficient: negative (bad past day → higher future vol).
    """
    df_train = splits["train"]
    y_train  = df_train["RV"]
    X_train  = sm.add_constant(df_train[["RV_d", "RV_w", "RV_m", "lev_d"]])

    maxlags = int(np.floor(4 * (len(df_train) / 100) ** (2 / 9)))
    results  = sm.OLS(y_train, X_train).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    conf_int = results.conf_int(alpha=0.05)

    params = {
        name: {"mean": float(results.params[name]), "sd": float(results.bse[name]),
               "lower": float(conf_int.loc[name, 0]), "upper": float(conf_int.loc[name, 1]),
               "pvalue": float(results.pvalues[name])}
        for name in X_train.columns
    }

    all_y, all_yhat, all_labels, split_metrics = [], [], [], {}
    for label, df in splits.items():
        X    = sm.add_constant(df[["RV_d", "RV_w", "RV_m", "lev_d"]], has_constant="add")
        y    = df["RV"].values
        yhat = results.predict(X).values
        all_y.append(y); all_yhat.append(yhat)
        all_labels.extend([label] * len(y))
        m = eval_split(y, yhat)
        m["adj_r2"] = adj_r2(m["r2"], m["n"], k=4)
        split_metrics[label] = m

    return _make_har_fit(
        "LevHAR (Corsi & Renò 2012), OLS + Newey-West HAC",
        all_y, all_yhat, all_labels, splits, params, results, maxlags, split_metrics,
    )


def _make_har_fit(
    name, all_y, all_yhat, all_labels, splits, params, results, maxlags, split_metrics,
) -> Tuple[HARFit, Any]:
    """Assemble a HARFit from the common parts shared by all three OLS models."""
    rv_actual = np.concatenate(all_y)
    rv_fitted = np.concatenate(all_yhat)
    index     = pd.concat(list(splits.values())).index
    diagnostics = {
        "r_squared":     results.rsquared,
        "adj_r_squared": results.rsquared_adj,
        "n_train":       int(results.nobs),
        "hac_maxlags":   maxlags,
        "f_statistic":   results.fvalue,
        "f_pvalue":      results.f_pvalue,
        "durbin_watson": sm.stats.stattools.durbin_watson(results.resid),
        "split_metrics": split_metrics,
    }
    fit = HARFit(
        name=name, index=index,
        rv_actual=rv_actual, rv_fitted=rv_fitted, resid=rv_actual - rv_fitted,
        split_labels=np.array(all_labels), params=params, diagnostics=diagnostics,
    )
    return fit, results


# ---------------------------------------------------------------------------
# Rolling-window refit — generic (works for all three model variants)
# ---------------------------------------------------------------------------

def rolling_window_predict(
    df_har: pd.DataFrame,
    test_index: pd.Index,
    config: Dict[str, Any],
    target_col: str = "RV",
    feature_cols: Optional[list] = None,
    back_transform=None,
) -> pd.Series:
    """Walk-forward, daily-refit HAR prediction over test_index.

    target_col    — y column to fit ("RV" for standard/LevHAR, "log_RV" for Log-HAR)
    feature_cols  — X columns (default: standard HAR ["RV_d","RV_w","RV_m"])
    back_transform — optional callable applied to each prediction (np.exp for Log-HAR)
    """
    if feature_cols is None:
        feature_cols = ["RV_d", "RV_w", "RV_m"]

    window     = config["rolling_window"]
    full_index = df_har.index
    preds: dict = {}

    for i, date in enumerate(test_index):
        pos          = full_index.get_loc(date)
        train_window = df_har.iloc[pos - window : pos]
        if len(train_window) < window:
            continue
        X_w   = sm.add_constant(train_window[feature_cols])
        model = sm.OLS(train_window[target_col], X_w).fit()
        x_day = sm.add_constant(df_har.loc[[date], feature_cols], has_constant="add")
        pred  = float(model.predict(x_day).iloc[0])
        preds[date] = back_transform(pred) if back_transform is not None else pred

    return pd.Series(preds, name="RV_pred_rolling").sort_index()


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def print_split_summary(splits: Dict[str, pd.DataFrame], df_har: pd.DataFrame) -> None:
    print("  Splits (70/10/20 %):")
    for label, df_s in splits.items():
        pct = 100 * len(df_s) / len(df_har)
        print(f"    {label:6s}: {len(df_s):5d} rows  "
              f"{df_s.index.min().date()} → {df_s.index.max().date()}  ({pct:.0f}%)")


def print_metrics_table(rows: list, header: str = "--- Performance ---") -> None:
    print(f"\n{header}")
    print(f"{'Model':38s} {'Split':8s} {'N':>6s} {'R²':>8s} {'RMSE':>8s} {'MAE':>8s}")
    for row in rows:
        tag = "  ← OOS" if row.get("oos") else ""
        print(f"{row['model']:38s} {row['split']:8s} {row['n']:6d} "
              f"{row['r2']:8.4f} {row['rmse']:8.4f} {row['mae']:8.4f}{tag}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_SPLIT_COLORS = {"train": "C0", "val": "C2", "test": "C1"}
_SPLIT_NAMES  = {"train": "train", "val": "validation", "test": "test (held out)"}


# ---------------------------------------------------------------------------
# ML model fitting — shared assembler (no statsmodels result object needed)
# ---------------------------------------------------------------------------

def _make_ml_harfit(
    name: str,
    all_y: list,
    all_yhat: list,
    all_labels: list,
    splits: Dict[str, pd.DataFrame],
    params: dict,
    split_metrics: dict,
    extra_diag: Optional[dict] = None,
) -> HARFit:
    """Assemble a HARFit from sklearn-style model outputs (no p-values)."""
    return HARFit(
        name=name,
        index=pd.concat(list(splits.values())).index,
        rv_actual=np.concatenate(all_y),
        rv_fitted=np.concatenate(all_yhat),
        resid=np.concatenate(all_y) - np.concatenate(all_yhat),
        split_labels=np.array(all_labels),
        params=params,
        diagnostics={"split_metrics": split_metrics, **(extra_diag or {})},
    )


def _sklearn_params(intercept: float, coef: np.ndarray, feature_cols: list) -> dict:
    """Build a params dict from sklearn model coefficients (p-values set to NaN)."""
    nan = float("nan")
    return {
        "const": {"mean": float(intercept), "sd": nan, "lower": nan, "upper": nan, "pvalue": nan},
        **{col: {"mean": float(coef[i]), "sd": nan, "lower": nan, "upper": nan, "pvalue": nan}
           for i, col in enumerate(feature_cols)},
    }


# ---------------------------------------------------------------------------
# ML model fitting — Baseline (unregularised OLS via sklearn)
# ---------------------------------------------------------------------------

def fit_baseline_har(
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Tuple[HARFit, Any]:
    """Plain OLS via sklearn — identical coefficients to Standard HAR but no HAC SE.

    Use this as a sanity-check baseline: it should closely track Standard HAR-RV
    on R² / RMSE. Coefficients have no standard errors or p-values.
    """
    from sklearn.linear_model import LinearRegression

    feature_cols = ["RV_d", "RV_w", "RV_m"]
    df_train = splits["train"]
    model = LinearRegression(fit_intercept=True)
    model.fit(df_train[feature_cols].values, df_train["RV"].values)

    all_y, all_yhat, all_labels, split_metrics = [], [], [], {}
    for label, df in splits.items():
        y    = df["RV"].values
        yhat = model.predict(df[feature_cols].values)
        all_y.append(y); all_yhat.append(yhat)
        all_labels.extend([label] * len(y))
        split_metrics[label] = eval_split(y, yhat)

    return _make_ml_harfit(
        "Baseline Linear Regression (sklearn OLS, no HAC SE)",
        all_y, all_yhat, all_labels, splits,
        _sklearn_params(model.intercept_, model.coef_, feature_cols),
        split_metrics,
        extra_diag={"alpha": None, "n_nonzero": 3},
    ), model


# ---------------------------------------------------------------------------
# ML model fitting — Ridge (L2) with CV-selected lambda
# ---------------------------------------------------------------------------

def fit_ridge_har(
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Tuple[HARFit, Any]:
    """Ridge regression on HAR features with 5-fold CV lambda selection.

    Lambda (alpha) is selected on the training split by cross-validation over
    50 values log-spaced in [1e-4, 1e4]. The selected alpha is stored in
    diagnostics["alpha"]. Features are the same as Standard HAR (RV_d, RV_w, RV_m)
    so results are directly comparable.
    """
    import warnings as _w
    from sklearn.linear_model import RidgeCV, Ridge

    feature_cols = ["RV_d", "RV_w", "RV_m"]
    alphas = np.logspace(-4, 4, 50)

    df_train = splits["train"]
    X_tr, y_tr = df_train[feature_cols].values, df_train["RV"].values

    with _w.catch_warnings():
        _w.simplefilter("ignore")
        cv = RidgeCV(alphas=alphas, fit_intercept=True, cv=5)
        cv.fit(X_tr, y_tr)

    best_alpha = float(cv.alpha_)
    model = Ridge(alpha=best_alpha, fit_intercept=True)
    model.fit(X_tr, y_tr)

    all_y, all_yhat, all_labels, split_metrics = [], [], [], {}
    for label, df in splits.items():
        y    = df["RV"].values
        yhat = model.predict(df[feature_cols].values)
        all_y.append(y); all_yhat.append(yhat)
        all_labels.extend([label] * len(y))
        split_metrics[label] = eval_split(y, yhat)

    return _make_ml_harfit(
        f"Ridge HAR (α={best_alpha:.4g}, 5-fold CV on training set)",
        all_y, all_yhat, all_labels, splits,
        _sklearn_params(model.intercept_, model.coef_, feature_cols),
        split_metrics,
        extra_diag={"alpha": best_alpha, "n_nonzero": int(np.sum(np.abs(model.coef_) > 1e-10))},
    ), model


# ---------------------------------------------------------------------------
# ML model fitting — Lasso (L1) with CV-selected lambda
# ---------------------------------------------------------------------------

def fit_lasso_har(
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Tuple[HARFit, Any]:
    """Lasso regression on HAR features with 5-fold CV lambda selection.

    Lambda is selected by LassoCV on the training split. Lasso may zero out
    one or more HAR lags (sparsity); the count of nonzero coefficients is stored
    in diagnostics["n_nonzero"]. Features identical to Standard HAR for comparability.
    """
    import warnings as _w
    from sklearn.linear_model import LassoCV, Lasso

    feature_cols = ["RV_d", "RV_w", "RV_m"]

    df_train = splits["train"]
    X_tr, y_tr = df_train[feature_cols].values, df_train["RV"].values

    with _w.catch_warnings():
        _w.simplefilter("ignore")
        cv = LassoCV(cv=5, max_iter=20000, fit_intercept=True, random_state=0)
        cv.fit(X_tr, y_tr)

    best_alpha = float(cv.alpha_)
    model = Lasso(alpha=best_alpha, fit_intercept=True, max_iter=20000)
    model.fit(X_tr, y_tr)

    n_nonzero = int(np.sum(np.abs(model.coef_) > 1e-10))
    all_y, all_yhat, all_labels, split_metrics = [], [], [], {}
    for label, df in splits.items():
        y    = df["RV"].values
        yhat = model.predict(df[feature_cols].values)
        all_y.append(y); all_yhat.append(yhat)
        all_labels.extend([label] * len(y))
        split_metrics[label] = eval_split(y, yhat)

    return _make_ml_harfit(
        f"Lasso HAR (α={best_alpha:.4g}, 5-fold CV on training set)",
        all_y, all_yhat, all_labels, splits,
        _sklearn_params(model.intercept_, model.coef_, feature_cols),
        split_metrics,
        extra_diag={"alpha": best_alpha, "n_nonzero": n_nonzero},
    ), model


# ---------------------------------------------------------------------------
# Rolling-window predict — generic sklearn estimator
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# ML model fitting — Neural Network (feedforward MLP)
# ---------------------------------------------------------------------------

def fit_nn_har(
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Tuple[HARFit, Any]:
    """Feed-forward neural network on HAR features (architecture from GFG beginners guide).

    Architecture: 3 inputs → 8 hidden neurons (ReLU) → 1 output (linear).
    Optimizer: Adam. Loss: MSE (regression adaptation from binary crossentropy).
    Features are standardised internally via sklearn Pipeline so raw-RV scale
    differences across equities don't affect training. No p-values available.
    diagnostics["n_iter"] = actual epochs until convergence.
    """
    import warnings as _w
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    feature_cols = ["RV_d", "RV_w", "RV_m"]
    df_train = splits["train"]

    with _w.catch_warnings():
        _w.simplefilter("ignore")
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(
                hidden_layer_sizes=(8,),
                activation="relu",
                solver="adam",
                max_iter=2000,
                random_state=0,
                n_iter_no_change=50,
                tol=1e-5,
            )),
        ])
        pipe.fit(df_train[feature_cols].values, df_train["RV"].values)

    mlp = pipe.named_steps["mlp"]

    all_y, all_yhat, all_labels, split_metrics = [], [], [], {}
    for label, df in splits.items():
        y    = df["RV"].values
        yhat = pipe.predict(df[feature_cols].values)
        all_y.append(y); all_yhat.append(yhat)
        all_labels.extend([label] * len(y))
        split_metrics[label] = eval_split(y, yhat)

    return _make_ml_harfit(
        f"Neural Network HAR (3→8→1, ReLU, Adam, {mlp.n_iter_} epochs)",
        all_y, all_yhat, all_labels, splits,
        params={},
        split_metrics=split_metrics,
        extra_diag={
            "alpha": None,
            "n_nonzero": float("nan"),
            "architecture": "3→8→1",
            "n_iter": int(mlp.n_iter_),
            "train_loss": float(mlp.loss_),
        },
    ), pipe


# ---------------------------------------------------------------------------
# Rolling-window predict — generic sklearn estimator
# ---------------------------------------------------------------------------

def rolling_nn_predict(
    df_har: pd.DataFrame,
    test_index: pd.Index,
    config: Dict[str, Any],
    feature_cols: Optional[list] = None,
) -> pd.Series:
    """Walk-forward rolling predict for the MLP. Features standardised per window.

    Uses a lighter iteration budget (max_iter=100) than the static fit so that
    rolling across ~1,000 test days per equity remains tractable.
    """
    import warnings as _w
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    if feature_cols is None:
        feature_cols = ["RV_d", "RV_w", "RV_m"]

    window     = config["rolling_window"]
    full_index = df_har.index
    preds: dict = {}

    for date in test_index:
        pos          = full_index.get_loc(date)
        train_window = df_har.iloc[pos - window : pos]
        if len(train_window) < window:
            continue

        X = train_window[feature_cols].values
        y = train_window["RV"].values

        scaler  = StandardScaler()
        X_sc    = scaler.fit_transform(X)

        with _w.catch_warnings():
            _w.simplefilter("ignore")
            model = MLPRegressor(
                hidden_layer_sizes=(8,), activation="relu", solver="adam",
                max_iter=100, random_state=0, n_iter_no_change=5,
            )
            model.fit(X_sc, y)

        x_day       = scaler.transform(df_har.loc[[date], feature_cols].values)
        preds[date] = float(model.predict(x_day)[0])

    return pd.Series(preds, name="RV_pred_rolling").sort_index()


# ---------------------------------------------------------------------------
# ML model fitting — Random Forest
# ---------------------------------------------------------------------------

def fit_rf_har(
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Tuple[HARFit, Any]:
    """Random Forest regressor on HAR features (RV_d, RV_w, RV_m).

    300 trees, no depth limit, min_samples_leaf=5 to prevent overfitting.
    No feature scaling needed (RF is scale-invariant). Feature importances
    (mean decrease in impurity) are stored in diagnostics instead of
    linear coefficients — they sum to 1 across the three HAR lags.
    """
    from sklearn.ensemble import RandomForestRegressor

    feature_cols = ["RV_d", "RV_w", "RV_m"]
    df_train = splits["train"]
    X_tr, y_tr = df_train[feature_cols].values, df_train["RV"].values

    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=5,
        random_state=0,
        n_jobs=-1,
    )
    model.fit(X_tr, y_tr)

    importances = dict(zip(feature_cols, model.feature_importances_.tolist()))

    all_y, all_yhat, all_labels, split_metrics = [], [], [], {}
    for label, df in splits.items():
        y    = df["RV"].values
        yhat = model.predict(df[feature_cols].values)
        all_y.append(y); all_yhat.append(yhat)
        all_labels.extend([label] * len(y))
        split_metrics[label] = eval_split(y, yhat)

    return _make_ml_harfit(
        "Random Forest HAR (300 trees, min_samples_leaf=5)",
        all_y, all_yhat, all_labels, splits,
        params={},
        split_metrics=split_metrics,
        extra_diag={
            "alpha": None,
            "n_nonzero": float("nan"),
            "n_estimators": 300,
            "importances": importances,
        },
    ), model


# ---------------------------------------------------------------------------
# Rolling-window predict — Random Forest
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# ML model fitting — Gradient Boosting
# ---------------------------------------------------------------------------

def fit_gb_har(
    splits: Dict[str, pd.DataFrame],
    config: Dict[str, Any],
) -> Tuple[HARFit, Any]:
    """Gradient Boosting regressor on HAR features (RV_d, RV_w, RV_m).

    Builds trees sequentially, each correcting the residuals of the previous
    stage via gradient descent in function space (MSE loss). Shallow trees
    (max_depth=3) with shrinkage (learning_rate=0.05) and mild subsampling
    (subsample=0.8) reduce overfitting. Feature importances stored in
    diagnostics instead of linear coefficients.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    feature_cols = ["RV_d", "RV_w", "RV_m"]
    df_train = splits["train"]
    X_tr, y_tr = df_train[feature_cols].values, df_train["RV"].values

    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=5,
        subsample=0.8,
        loss="squared_error",
        random_state=0,
    )
    model.fit(X_tr, y_tr)

    importances = dict(zip(feature_cols, model.feature_importances_.tolist()))

    all_y, all_yhat, all_labels, split_metrics = [], [], [], {}
    for label, df in splits.items():
        y    = df["RV"].values
        yhat = model.predict(df[feature_cols].values)
        all_y.append(y); all_yhat.append(yhat)
        all_labels.extend([label] * len(y))
        split_metrics[label] = eval_split(y, yhat)

    return _make_ml_harfit(
        "Gradient Boosting HAR (300 trees, lr=0.05, max_depth=3)",
        all_y, all_yhat, all_labels, splits,
        params={},
        split_metrics=split_metrics,
        extra_diag={
            "alpha": None,
            "n_nonzero": float("nan"),
            "n_estimators": 300,
            "learning_rate": 0.05,
            "train_loss": float(model.train_score_[-1]),
            "importances": importances,
        },
    ), model


# ---------------------------------------------------------------------------
# Rolling-window predict — Gradient Boosting
# ---------------------------------------------------------------------------

def rolling_gb_predict(
    df_har: pd.DataFrame,
    test_index: pd.Index,
    config: Dict[str, Any],
    feature_cols: Optional[list] = None,
) -> pd.Series:
    """Walk-forward rolling predict for Gradient Boosting.

    Uses 100 estimators per window (vs 300 for static) for speed.
    GB is scale-invariant so no StandardScaler needed.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    if feature_cols is None:
        feature_cols = ["RV_d", "RV_w", "RV_m"]

    window     = config["rolling_window"]
    full_index = df_har.index
    preds: dict = {}

    for date in test_index:
        pos          = full_index.get_loc(date)
        train_window = df_har.iloc[pos - window : pos]
        if len(train_window) < window:
            continue

        X = train_window[feature_cols].values
        y = train_window["RV"].values

        model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=5,
            subsample=0.8,
            loss="squared_error",
            random_state=0,
        )
        model.fit(X, y)
        preds[date] = float(model.predict(df_har.loc[[date], feature_cols].values)[0])

    return pd.Series(preds, name="RV_pred_rolling").sort_index()


def rolling_rf_predict(
    df_har: pd.DataFrame,
    test_index: pd.Index,
    config: Dict[str, Any],
    feature_cols: Optional[list] = None,
) -> pd.Series:
    """Walk-forward rolling predict for Random Forest.

    Refits a fresh RF (100 trees for speed) on the trailing rolling_window
    days before each test date. RF is scale-invariant so no StandardScaler.
    Much faster than rolling NN (~0.05s/window vs ~0.036s), so runtime is
    comparable despite more trees.
    """
    from sklearn.ensemble import RandomForestRegressor

    if feature_cols is None:
        feature_cols = ["RV_d", "RV_w", "RV_m"]

    window     = config["rolling_window"]
    full_index = df_har.index
    preds: dict = {}

    for date in test_index:
        pos          = full_index.get_loc(date)
        train_window = df_har.iloc[pos - window : pos]
        if len(train_window) < window:
            continue

        X = train_window[feature_cols].values
        y = train_window["RV"].values

        model = RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=5,
            random_state=0,
            n_jobs=-1,
        )
        model.fit(X, y)
        preds[date] = float(model.predict(df_har.loc[[date], feature_cols].values)[0])

    return pd.Series(preds, name="RV_pred_rolling").sort_index()


def rolling_ml_predict(
    df_har: pd.DataFrame,
    test_index: pd.Index,
    config: Dict[str, Any],
    estimator_class,
    alpha: Optional[float] = None,
    feature_cols: Optional[list] = None,
) -> pd.Series:
    """Walk-forward, daily-refit predict using any sklearn estimator.

    estimator_class — e.g. Ridge, Lasso, LinearRegression
    alpha           — regularisation strength (omit for LinearRegression)
    feature_cols    — default ["RV_d", "RV_w", "RV_m"]

    For Ridge/Lasso rolling: alpha is fixed to the value selected during the
    static (training-set) CV fit, so per-window re-cross-validation is avoided.
    """
    if feature_cols is None:
        feature_cols = ["RV_d", "RV_w", "RV_m"]

    window     = config["rolling_window"]
    full_index = df_har.index
    preds: dict = {}

    for date in test_index:
        pos          = full_index.get_loc(date)
        train_window = df_har.iloc[pos - window : pos]
        if len(train_window) < window:
            continue

        X = train_window[feature_cols].values
        y = train_window["RV"].values

        kwargs: dict = {"fit_intercept": True}
        if alpha is not None:
            kwargs["alpha"] = alpha
        if estimator_class.__name__ == "Lasso":
            kwargs["max_iter"] = 20000

        model = estimator_class(**kwargs)
        try:
            model.fit(X, y)
        except Exception:
            continue

        x_day       = df_har.loc[[date], feature_cols].values
        preds[date] = float(model.predict(x_day)[0])

    return pd.Series(preds, name="RV_pred_rolling").sort_index()


def plot_har_fit(fit: HARFit, title_prefix: str = "") -> None:
    """Two panels: full history colored by split, test period zoomed. Plots √RV."""
    vol_a = np.sqrt(np.clip(fit.rv_actual, 0, None))
    vol_f = np.sqrt(np.clip(fit.rv_fitted, 0, None))
    prefix = f"{title_prefix}: " if title_prefix else ""

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8))
    ax1.plot(fit.index, vol_a, color="grey", lw=0.5, alpha=0.7, label="actual")
    for split, color in _SPLIT_COLORS.items():
        mask = fit.split_labels == split
        ax1.plot(fit.index[mask], vol_f[mask], color=color, lw=0.9,
                 label=f"fitted — {_SPLIT_NAMES[split]}")
    ax1.set(title=f"{prefix}{fit.name} — full sample", ylabel="vol (%, √RV)")
    ax1.legend(fontsize=8)

    mask_t = fit.split_labels == "test"
    ax2.plot(fit.index[mask_t], vol_a[mask_t], color="grey", lw=1.0, alpha=0.8, label="actual")
    ax2.plot(fit.index[mask_t], vol_f[mask_t], color=_SPLIT_COLORS["test"],
             lw=1.0, label="predicted (test)")
    ax2.set(title="Test period", ylabel="vol (%, √RV)", xlabel="date")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    plt.show()

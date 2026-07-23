"""
HAR-RV v1 — static model (Corsi 2009).

Fits OLS once on the training split (70 %) and holds those coefficients
fixed for validation (10 %) and test (20 %). In-sample and out-of-sample
R², RMSE, and MAE are reported for all three splits.

Edit CONFIG below to point at a different data file or adjust split
fractions, then just run this script.

Save results to CSV:
    python har_standard.py --save-csv
    python har_standard.py --save-csv my_results.csv
"""

import argparse
import pandas as pd

from har_utils import (
    DEFAULT_CONFIG,
    load_data,
    garman_klass_rv,
    build_har_features,
    _check_no_lookahead,
    split_har_data,
    fit_har_ols,
    plot_har_fit,
    print_split_summary,
    print_metrics_table,
)

CONFIG = {**DEFAULT_CONFIG}   # override any key here to adapt to a new dataset

_DEFAULT_XLSX = "har_standard_results.xlsx"


def _sig_stars(p: float) -> str:
    import numpy as np
    if np.isnan(p): return "n/a"
    if p < 0.001:   return "***"
    if p < 0.01:    return "**"
    if p < 0.05:    return "*"
    return ""


def build_results_df(fit, config: dict) -> pd.DataFrame:
    """Return a single-row DataFrame with metrics and coefficients."""
    rows = []
    for split, m in fit.diagnostics["split_metrics"].items():
        row = {
            "model":        fit.name,
            "split":        split,
            "rv_estimator": config.get("rv_method", "garman_klass"),
            "r2":           m["r2"],
            "rmse":         m["rmse"],
            "mae":          m["mae"],
            "n":            m["n"],
        }
        for coef in ("const", "RV_d", "RV_w", "RV_m"):
            p = fit.params.get(coef, {})
            row[f"beta_{coef}"]     = p.get("mean",   float("nan"))
            row[f"beta_{coef}_sig"] = _sig_stars(p.get("pvalue", float("nan")))
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HAR-RV v1 — static model",
        epilog=(f"  python har_standard.py --save-xlsx          # save to {_DEFAULT_XLSX}\n"
                f"  python har_standard.py --save-xlsx my.xlsx"),
    )
    parser.add_argument("--save-xlsx", nargs="?", const=_DEFAULT_XLSX, metavar="PATH",
                        help=f"Export metrics + coefficients to Excel (default: {_DEFAULT_XLSX})")
    args = parser.parse_args()

    df     = load_data(CONFIG)
    rv     = garman_klass_rv(df)
    df_har = build_har_features(rv)

    print(f"\n{len(df_har)} rows after warm-up drop (dropped {len(rv) - len(df_har)})")
    print("\nRealized variance summary (percent^2 units):")
    print(rv.describe())
    print("\nTop 10 highest realized-variance days:")
    print(rv.nlargest(10))

    _check_no_lookahead(rv, df_har)

    splits = split_har_data(df_har, CONFIG)
    print_split_summary(splits, df_har)

    fit, results = fit_har_ols(splits, CONFIG)

    print()
    print(results.summary())
    print(f"\nNewey-West HAC maxlags (training sample): {fit.diagnostics['hac_maxlags']}")
    beta_sum = sum(fit.params[k]["mean"] for k in ("RV_d", "RV_w", "RV_m"))
    print(f"beta_D + beta_W + beta_M = {beta_sum:.4f}  "
          "(persistence check; expect < 1, typically 0.85-0.97)")

    rows = [
        {"model": "Static (fixed train coef.)", "split": label, **m, "oos": label != "train"}
        for label, m in fit.diagnostics["split_metrics"].items()
    ]
    print_metrics_table(rows)

    if args.save_xlsx:
        df_out = build_results_df(fit, CONFIG)
        df_out.to_excel(args.save_xlsx, index=False)
        print(f"\nSaved: {args.save_xlsx}")
    else:
        print(f"\nTip: python har_standard.py --save-xlsx  to export results to Excel.")

    plot_har_fit(fit)

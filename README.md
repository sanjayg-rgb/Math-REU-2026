# Markov Chains and Regime-Dependent Volatility Forecasting

![Python](https://img.shields.io/badge/python-3-blue)
![UChicago Math REU 2026](https://img.shields.io/badge/UChicago-Math%20REU%202026-800000)
[![Paper](https://img.shields.io/badge/paper-PDF-lightgrey)](Gopalakrishnan_Sanjay_Math_REU_Paper.pdf)

Which volatility forecasting model works best depends on the market regime. This project uses a Markov-switching filter (Hamilton, 1989) to split 20 years of data on 30 equity indices into calm and stressed regimes. It then compares linear HAR models, regularized regressions, and tree-based machine learning models, all estimated on the same HAR features. No single model wins everywhere: Log-HAR forecasts best in calm periods, and LevHAR forecasts best under stress.

**Paper:** [Markov Chains and Regime-Dependent Volatility Forecasting](Gopalakrishnan_Sanjay_Math_REU_Paper.pdf) (UChicago Math REU 2026)

> **Note on AI use:** I chose the models, research design, and parameters. The code was written with Claude Code.

## Key Findings

- **Calm regimes favor Log-HAR.** The log transform compresses extreme observations, so no single day dominates the coefficient estimates, and rolling re-estimation can track gradual drift.
- **Stressed regimes favor LevHAR.** Adding signed negative returns captures the asymmetric volatility that follows price declines, when deleveraging and forced selling amplify moves.
- **Rolling windows help only with gradual drift.** They beat static fits mainly on non-US markets with frequent structural breaks.
- **Machine learning helps on thin markets.** Tree-based models add value on thinly traded, less efficient indices where the linear HAR assumption breaks down. On liquid markets they mostly add noise.
- **Implication:** use the filter's regime probabilities to switch models instead of committing to one specification.

## Repository Contents

| File | What it does |
|---|---|
| `har_utils.py` | Shared helpers used by every script |
| `har_standard.py` | Static HAR-RV on a single index with a 70/10/20 train/validation/test split |
| `har_ols.py` | Standard HAR, Log-HAR, and LevHAR across all indices, using OLS with Newey-West standard errors and a 252-day rolling refit |
| `har_multi.py` | Six HAR variants per index: static and rolling versions of Standard HAR, Log-HAR, and LevHAR |
| `har_ridge.py` | Ridge regression on HAR features, with the penalty chosen by 5-fold cross-validation |
| `har_lasso.py` | Lasso regression on HAR features; reports how many HAR lags survive |
| `har_rf.py` | Random forest on HAR features, static and rolling |
| `har_gb.py` | Gradient boosting on HAR features, static and rolling |
| `har_all_5040.py` | Runs every model family with a 50/10/40 split and writes per-index prediction CSVs |
| `Original Test Models/` | First versions of the static and rolling HAR models |
| `terminal_comands` | Older run notes; see Usage below for current commands |
| `Gopalakrishnan_Sanjay_Math_REU_Paper.pdf` | The paper |

## Usage

Install dependencies:

```bash
pip install numpy pandas statsmodels scikit-learn matplotlib openpyxl
```

Point each script at your data file by editing `CONFIG` at the top:

```python
CONFIG = {
    "data_path": "path/to/your_index_data.xlsx",
    # ...
}
```

Run:

```bash
python har_multi.py                 # six HAR variants, every index
python har_multi.py --save-csv      # also writes ./har_output/metrics_summary.csv
python har_ridge.py --save-xlsx     # Ridge, with metrics exported to Excel
python har_all_5040.py --save-xlsx  # every model family, per-index prediction CSVs
```

Scripts report R², RMSE, and MAE by split and model, and most also save diagnostic plots.

## Data

Daily index data comes from LSEG Workspace and Yahoo Finance and is not included in this repo.

- The scripts expect one Excel workbook with one sheet per index.
- Sheets with Open, High, Low, and Close columns use the Garman-Klass realized variance estimator. Sheets with only Close use squared returns.
- The multi-index scripts find every sheet automatically.
- The paper's results use 30 indices over 20 years.

## Key References

- Hamilton, J. D. (1989). A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle. *Econometrica*.
- Christensen, K., Siggaard, M., and Veliyev, B. (2023). A Machine Learning Approach to Volatility Forecasting. *Journal of Financial Econometrics*.
- Audrino, F., and Chassot, J. (2024). HARd to Beat: The Overlooked Impact of Rolling Windows in the Era of Machine Learning. *arXiv*.

## Acknowledgments

Thanks to my mentor, Mihika Singh Kushwah.

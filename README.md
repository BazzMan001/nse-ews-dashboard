# NSE Volatility Early Warning System (2003–2024)



Leakage-free Streamlit monitoring dashboard for Nigerian Stock Exchange (NSE-ASI) high-volatility regime alerts, built for undergraduate thesis reproducibility (Department of Statistics, University of Ibadan).



## Live App

**Streamlit Community Cloud:** `https://nse-ews-dashboard-hfufwbskn5noy4ajd4qgd2.streamlit.app`

 **Entrypoint:** `ews_causal_2003_2024_dashboard.py` (separate from the legacy 2008–2024 `app.py` prototype)



## Modeling & Leakage Controls

 **Sample:** `2003-03` to `2024-12` (`n = 261`), `t - 2` lead horizon.

- **Primary Specification:** Regularized Random Forest (`max_depth=2`, `min_samples_leaf=10`, `max_features=2`, `class_weight="balanced_subsample"`) on the Core-4 levels (`SVI_Expanding_t2`, `Lagged_Oil_Vola`, `Lagged_NSE_ASI_Return`, `Lagged_FX_Vola`).

- **Sensitivity Modes:** Unregularized Core-4 RF (holdout rank-order check) and 8-feature stationary-transformed RF (`d_Inflation`, `d_M2_Growth`, `d_FX_Trend`, `log_FX_Vola`, `log_Oil_Vola`).

 **Validation:** 5-fold expanding `TimeSeriesSplit` plus a strict `2016-01`–`2024-12` temporal holdout against the locked `2000–2015` Q_{90} `Volatility_Regime` target.

 **Guardrails:** Excludes `SVI_FullSample_t2`, enforces monthly calendar alignment (`MS`) prior to differencing, and frames alerts as relative top-quantile watchlists rather than binary `0.50` triggers.



## Repository Structure

 `ews_causal_2003_2024_dashboard.py` — Main Streamlit app using relative paths.

- `requirements.txt` — Python dependencies (`numpy`, `pandas`, `openpyxl`, `scikit-learn`, `plotly`, `streamlit`).

 `data/Lagged_Master_2000_2024_Dataset_8.xlsx` — Master lagged dataset.

 `chapter4_exports` — Verified Chapter 4 CSV outputs (`table_4_2_stationarity_diagnostics.csv`, `table_4_3_rf_ablation_results.csv`, `table_4_4_holdout_2016_2024_predictions.csv`).



## Local Run

```bash

pip install -r requirements.txt

streamlit run ews_causal_2003_2024_dashboard.py




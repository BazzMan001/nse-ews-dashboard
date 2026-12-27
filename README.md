\# NSE Volatility Early Warning System (2003–2024)



Leakage-free Streamlit monitoring dashboard for Nigerian Stock Exchange (NSE-ASI) high-volatility regime alerts, built for undergraduate thesis reproducibility (Department of Statistics, University of Ibadan).



\## Live App

\- \*\*Streamlit Community Cloud:\*\* `https://nse-ews-dashboard-hfufwbskn5noy4ajd4qgd2.streamlit.app`

\- \*\*Entrypoint:\*\* `ews\_causal\_2003\_2024\_dashboard.py` (separate from the legacy 2008–2024 `app.py` prototype)



\## Modeling \& Leakage Controls

\- \*\*Sample:\*\* `2003-03` to `2024-12` (`n = 261`), `t - 2` lead horizon.

\- \*\*Primary Specification:\*\* Regularized Random Forest (`max\_depth=2`, `min\_samples\_leaf=10`, `max\_features=2`, `class\_weight="balanced\_subsample"`) on the Core-4 levels (`SVI\_Expanding\_t2`, `Lagged\_Oil\_Vola`, `Lagged\_NSE\_ASI\_Return`, `Lagged\_FX\_Vola`).

\- \*\*Sensitivity Modes:\*\* Unregularized Core-4 RF (holdout rank-order check) and 8-feature stationary-transformed RF (`d\_Inflation`, `d\_M2\_Growth`, `d\_FX\_Trend`, `log\_FX\_Vola`, `log\_Oil\_Vola`).

\- \*\*Validation:\*\* 5-fold expanding `TimeSeriesSplit` plus a strict `2016-01`–`2024-12` temporal holdout against the locked `2000–2015` Q\_{90} `Volatility\_Regime` target.

\- \*\*Guardrails:\*\* Excludes `SVI\_FullSample\_t2`, enforces monthly calendar alignment (`MS`) prior to differencing, and frames alerts as relative top-quantile watchlists rather than binary `0.50` triggers.



\## Repository Structure

\- `ews\_causal\_2003\_2024\_dashboard.py` — Main Streamlit app using relative paths.

\- `requirements.txt` — Python dependencies (`numpy`, `pandas`, `openpyxl`, `scikit-learn`, `plotly`, `streamlit`).

\- `data/Lagged\_Master\_2000\_2024\_Dataset\_8.xlsx` — Master lagged dataset.

\- `chapter4\_exports/` — Verified Chapter 4 CSV outputs (`table\_4\_2\_stationarity\_diagnostics.csv`, `table\_4\_3\_rf\_ablation\_results.csv`, `table\_4\_4\_holdout\_2016\_2024\_predictions.csv`).



\## Local Run

```bash

pip install -r requirements.txt

streamlit run ews\_causal\_2003\_2024\_dashboard.py




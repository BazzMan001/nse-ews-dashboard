import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit

st.set_page_config(
    page_title="NSE Volatility EWS (2003–2024) | Leakage-Free Dashboard",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_PATH = os.path.join(BASE_DIR, "data", "Lagged_Master_2000_2024_Dataset_8.xlsx")
EXPORTS_DIR = os.path.join(BASE_DIR, "chapter4_exports")

TARGET_COL = "Volatility_Regime"
CORE_4_COLS = [
    "SVI_Expanding_t2",
    "Lagged_Oil_Vola",
    "Lagged_NSE_ASI_Return",
    "Lagged_FX_Vola",
]
FULL_STAT_8_COLS = [
    "Lagged_NSE_ASI_Return",
    "d_Inflation",
    "d_M2_Growth",
    "log_FX_Vola",
    "d_FX_Trend",
    "log_Oil_Vola",
    "Lagged_Oil_Fluct",
    "SVI_Expanding_t2",
]

MODEL_SPECS = {
    "Primary: Core-4 Levels RF (d=2, leaf=10, bal_sub)": {
        "cols": CORE_4_COLS,
        "params": dict(
            n_estimators=500,
            max_depth=2,
            min_samples_leaf=10,
            max_features=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "role": "Best walk-forward tail precision (OOF PR-AUC = 0.1986 vs 0.1070 base rate).",
    },
    "Sensitivity A: Core-4 Levels RF (unreg, leaf=2, bal_sub)": {
        "cols": CORE_4_COLS,
        "params": dict(
            n_estimators=500,
            max_depth=None,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
        "role": "Highest 2016–2024 holdout rank-order (Holdout ROC-AUC = 0.5162).",
    },
    "Sensitivity B: 8-Feat Full-Stat RF (d=2, leaf=10, unweighted)": {
        "cols": FULL_STAT_8_COLS,
        "params": dict(
            n_estimators=500,
            max_depth=2,
            min_samples_leaf=10,
            max_features=2,
            class_weight=None,
            random_state=42,
            n_jobs=-1,
        ),
        "role": "Stationarity-transformed macro/FX sensitivity check (Holdout ROC-AUC = 0.5012).",
    },
}


# ---------------------------------------------------------------------------
# Causal Data Preparation (Cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_causal_dataset(master_path: str) -> pd.DataFrame:
    df = pd.read_excel(master_path, sheet_name="Sheet1")
    df.columns = [str(c).strip() for c in df.columns]
    df["dt"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("dt").reset_index(drop=True)

    raw_needed = [
        TARGET_COL,
        "Lagged_NSE_ASI_Return",
        "Lagged_Inflation",
        "Lagged_M2_Growth_CBN_YoY_t2",
        "Lagged_FX_Vola",
        "Lagged_FX_Trend",
        "Lagged_Oil_Vola",
        "Lagged_Oil_Fluct",
        "SVI_Expanding_t2",
    ]
    for col in raw_needed:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Enforce strict monthly calendar grid before backward differencing
    full_idx = pd.date_range(df["dt"].min(), df["dt"].max(), freq="MS")
    ym = df["dt"].dt.to_period("M").dt.to_timestamp()

    def monthly_diff(series: pd.Series) -> pd.Series:
        s = series.groupby(ym).last().reindex(full_idx)
        return ym.map(s.diff()).astype(float)

    df["d_Inflation"] = monthly_diff(df["Lagged_Inflation"])
    df["d_M2_Growth"] = monthly_diff(df["Lagged_M2_Growth_CBN_YoY_t2"])
    df["d_FX_Trend"] = monthly_diff(df["Lagged_FX_Trend"])
    df["log_FX_Vola"] = np.log1p(df["Lagged_FX_Vola"].clip(lower=0.0))
    df["log_Oil_Vola"] = np.log1p(df["Lagged_Oil_Vola"].clip(lower=0.0))

    df = df[df["dt"] >= "2003-03-01"].sort_values("dt").reset_index(drop=True)
    return df


@st.cache_data(show_spinner=False)
def load_chapter4_exports(exports_dir: str) -> dict:
    files = {
        "stationarity": os.path.join(exports_dir, "table_4_2_stationarity_diagnostics.csv"),
        "ablation": os.path.join(exports_dir, "table_4_3_rf_ablation_results.csv"),
        "holdout": os.path.join(exports_dir, "table_4_4_holdout_2016_2024_predictions.csv"),
    }
    loaded = {}
    for key, path in files.items():
        loaded[key] = pd.read_csv(path) if os.path.exists(path) else None
    return loaded


@st.cache_data(show_spinner=False)
def evaluate_model_pipeline(df: pd.DataFrame, spec_name: str) -> dict:
    spec = MODEL_SPECS[spec_name]
    cols = spec["cols"]
    params = spec["params"]

    m = df[["dt", "Date", TARGET_COL] + cols].dropna().sort_values("dt").reset_index(drop=True)
    X = m[cols]
    y = m[TARGET_COL].astype(int)

    # 1. Expanding TimeSeriesSplit (5 folds, fit strictly inside each fold)
    tscv = TimeSeriesSplit(n_splits=5)
    oof_dt, oof_y, oof_p, fold_records = [], [], [], []

    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X), start=1):
        clf = RandomForestClassifier(**params)
        clf.fit(X.iloc[tr_idx], y.iloc[tr_idx])
        proba = clf.predict_proba(X.iloc[va_idx])[:, 1]

        y_va = y.iloc[va_idx].to_numpy()
        oof_dt.extend(m.loc[va_idx, "dt"])
        oof_y.extend(y_va)
        oof_p.extend(proba)

        fold_records.append(
            {
                "Fold": fold,
                "Train Window": f"{m.loc[tr_idx[0], 'dt']:%Y-%m} .. {m.loc[tr_idx[-1], 'dt']:%Y-%m}",
                "Val Window": f"{m.loc[va_idx[0], 'dt']:%Y-%m} .. {m.loc[va_idx[-1], 'dt']:%Y-%m}",
                "Val N": len(va_idx),
                "Crisis Months": int(y_va.sum()),
                "Fold PR-AUC": round(float(average_precision_score(y_va, proba)), 4) if y_va.sum() > 0 else np.nan,
                "Fold ROC-AUC": round(float(roc_auc_score(y_va, proba)), 4) if len(np.unique(y_va)) > 1 else np.nan,
            }
        )

    oof_df = pd.DataFrame({"dt": oof_dt, "y_true": oof_y, "risk_score": oof_p})

    # 2. Temporal Holdout: Train 2003-2015, Test 2016-2024
    tr_mask = m["dt"] <= "2015-12-01"
    te_mask = m["dt"] >= "2016-01-01"

    rf_hold = RandomForestClassifier(**params)
    rf_hold.fit(X.loc[tr_mask], y.loc[tr_mask])
    te_proba = rf_hold.predict_proba(X.loc[te_mask])[:, 1]

    hold_df = m.loc[te_mask, ["dt", "Date", TARGET_COL] + cols].copy()
    hold_df["risk_score"] = te_proba

    imp_series = pd.Series(rf_hold.feature_importances_, index=cols).sort_values(ascending=True)

    return {
        "oof_df": oof_df,
        "folds_df": pd.DataFrame(fold_records),
        "hold_df": hold_df,
        "importances": imp_series,
        "oof_pr": float(average_precision_score(oof_df["y_true"], oof_df["risk_score"])),
        "oof_roc": float(roc_auc_score(oof_df["y_true"], oof_df["risk_score"])),
        "oof_base": float(oof_df["y_true"].mean()),
        "hold_pr": float(average_precision_score(hold_df[TARGET_COL], hold_df["risk_score"])),
        "hold_roc": float(roc_auc_score(hold_df[TARGET_COL], hold_df["risk_score"])),
        "hold_base": float(hold_df[TARGET_COL].mean()),
    }


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
st.sidebar.title("EWS Control Panel")
master_file = st.sidebar.text_input("Master Excel Path", value=MASTER_PATH)
exports_folder = st.sidebar.text_input("Chapter 4 Exports Folder", value=EXPORTS_DIR)

selected_spec = st.sidebar.selectbox("Model Specification", list(MODEL_SPECS.keys()), index=0)
watchlist_pct = st.sidebar.slider(
    "Watchlist Alert Quantile (Top Risk %)",
    min_value=5,
    max_value=30,
    value=15,
    step=5,
    help="Flags months in the top X% of predicted t-2 risk scores rather than relying on a static 0.50 cutoff.",
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Causal Guardrails Active:**\n"
    "- Sample: `2003-03` to `2024-12` (`n = 261`)\n"
    "- Lead horizon: `t - 2` months\n"
    "- `SVI_FullSample_t2` excluded\n"
    "- Target: Locked `2000–2015` $Q_{90}$ (`Volatility_Regime`)"
)

# ---------------------------------------------------------------------------
# Main Header & Load Data
# ---------------------------------------------------------------------------
st.title("Nigerian Stock Market (NSE-ASI) Early Warning System (2003–2024)")
st.caption(
    "Leakage-Free Walk-Forward & 2016–2024 Holdout Monitor | Department of Statistics, University of Ibadan"
)

if not os.path.exists(master_file):
    st.error(f"Master dataset not found at: `{master_file}`")
    st.stop()

df_causal = load_causal_dataset(master_file)
exports = load_chapter4_exports(exports_folder)
res = evaluate_model_pipeline(df_causal, selected_spec)

st.info(f"**Active Specification:** {MODEL_SPECS[selected_spec]['role']}")

# KPI Summary Row
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Walk-Forward OOF PR-AUC",
    f"{res['oof_pr']:.4f}",
    delta=f"{res['oof_pr'] - res['oof_base']:+.4f} vs {res['oof_base']:.4f} base",
)
k2.metric(
    "Walk-Forward OOF ROC-AUC",
    f"{res['oof_roc']:.4f}",
    delta=f"{res['oof_roc'] - 0.50:+.4f} vs 0.50 random",
)
k3.metric(
    "2016–2024 Holdout PR-AUC",
    f"{res['hold_pr']:.4f}",
    delta=f"{res['hold_pr'] - res['hold_base']:+.4f} vs {res['hold_base']:.4f} base",
)
k4.metric(
    "2016–2024 Holdout ROC-AUC",
    f"{res['hold_roc']:.4f}",
    delta=f"{res['hold_roc'] - 0.50:+.4f} vs 0.50 random",
)

# ---------------------------------------------------------------------------
# Dashboard Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Walk-Forward & Holdout Risk Monitor",
        "2. 2016–2024 Crisis Episode Audit",
        "3. Chapter 4 Ablation & Stationarity Tables",
        "4. Methodological Scope & Limitations",
    ]
)

with tab1:
    st.subheader("2016–2024 Out-of-Sample Risk Score Trajectory (Trained Strictly on 2003–2015)")
    hold_df = res["hold_df"].copy()
    cutoff_val = float(np.quantile(hold_df["risk_score"], 1.0 - watchlist_pct / 100.0))
    hold_df["Watchlist_Alert"] = (hold_df["risk_score"] >= cutoff_val).astype(int)

    prec_w = precision_score(hold_df[TARGET_COL], hold_df["Watchlist_Alert"], zero_division=0)
    rec_w = recall_score(hold_df[TARGET_COL], hold_df["Watchlist_Alert"], zero_division=0)

    c_a, c_b, c_c = st.columns(3)
    c_a.metric(f"Top-{watchlist_pct}% Score Cutoff", f"{cutoff_val:.4f}")
    c_b.metric("Holdout Watchlist Precision", f"{prec_w:.3f}")
    c_c.metric("Holdout Watchlist Recall", f"{rec_w:.3f}")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hold_df["dt"],
            y=hold_df["risk_score"],
            mode="lines+markers",
            name="Predicted t-2 Risk Score",
            line=dict(color="#1f4e78", width=2),
            marker=dict(size=6),
        )
    )
    fig.add_hline(
        y=cutoff_val,
        line_dash="dash",
        line_color="#d95f02",
        annotation_text=f"Top-{watchlist_pct}% Watchlist Cutoff ({cutoff_val:.3f})",
    )

    crisis_dates = hold_df.loc[hold_df[TARGET_COL] == 1, "dt"]
    for cdt in crisis_dates:
        fig.add_vrect(
            x0=cdt - pd.Timedelta(days=12),
            x1=cdt + pd.Timedelta(days=12),
            fillcolor="crimson",
            opacity=0.18,
            layer="below",
            line_width=0,
        )

    fig.update_layout(
        height=400,
        xaxis_title="Month (2016–2024 Holdout)",
        yaxis_title="Predicted High-Volatility Probability",
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    col_left, col_right = st.columns([1.35, 1])
    with col_left:
        st.markdown("**Expanding `TimeSeriesSplit` Fold Breakdown (5 Folds)**")
        st.dataframe(res["folds_df"], use_container_width=True, hide_index=True)
    with col_right:
        st.markdown("**Predictor MDI Importances (2003–2015 Fit)**")
        imp_df = res["importances"].reset_index()
        imp_df.columns = ["Predictor", "Importance"]
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Predictor",
            orientation="h",
            color_discrete_sequence=["#2b5c8f"],
        )
        fig_imp.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_imp, use_container_width=True)

with tab2:
    st.subheader("Actual High-Volatility Months in 2016–2024 (`Volatility_Regime == 1`, n = 8)")
    st.write(
        "Inspecting the 8 post-2015 regime spikes highlights why persistent episodes (e.g., `2016-05`, `2020-03`) "
        "score higher than sudden exogenous shocks whose `t - 2` predictors were still calm."
    )
    actual_pos = hold_df[hold_df[TARGET_COL] == 1].copy()
    st.dataframe(actual_pos.drop(columns=["dt"]), use_container_width=True, hide_index=True)

    if exports["holdout"] is not None:
        st.markdown("**Saved Chapter 4 Cross-Model Holdout Log (`table_4_4_holdout_2016_2024_predictions.csv`)**")
        st.dataframe(exports["holdout"], use_container_width=True, hide_index=True)
    else:
        st.warning("`table_4_4_holdout_2016_2024_predictions.csv` not found in Chapter 4 exports folder.")

with tab3:
    st.subheader("Chapter 4 Verified Exports")
    if exports["ablation"] is not None:
        st.markdown("**Table 4.3: Feature-Set & Regularization Ablation (`table_4_3_rf_ablation_results.csv`)**")
        st.dataframe(exports["ablation"], use_container_width=True, hide_index=True)
    else:
        st.warning("`table_4_3_rf_ablation_results.csv` not found.")

    if exports["stationarity"] is not None:
        st.markdown("**Table 4.2: Pre- & Post-Transform Stationarity Diagnostics (`table_4_2_stationarity_diagnostics.csv`)**")
        st.dataframe(exports["stationarity"], use_container_width=True, hide_index=True)
    else:
        st.warning("`table_4_2_stationarity_diagnostics.csv` not found.")

with tab4:
    st.subheader("Empirical Interpretation & EWS Operational Guardrails")
    st.markdown(
        """
        1. **Why Core-4 Regularized RF is Primary:** Pruning drifting macro levels (`Lagged_Inflation`,
           `Lagged_M2_Growth_CBN_YoY_t2`) and constraining tree depth (`max_depth=2`, `min_samples_leaf=10`)
           lifts pooled walk-forward PR-AUC from `0.0790` to `0.1986` against a `0.1070` base rate.
        2. **Why ROC-AUC Remains Near 0.50:** Across all tested feature sets, stationarity transforms,
           recency-weighted windows, and adaptive Q_{90} thresholds, walk-forward ROC-AUC stays below `0.50`
           (`0.4614` for Core-4 RF; `0.5162` max on `2016–2024` holdout). Sudden shocks at a two-month (`t - 2`)
           lead horizon cannot be rank-ordered across calm regimes using lagged macro-financial variables alone.
        3. **Operational Use:** Treat dashboard outputs as **early-warning risk watchlists** (`Top-10%` to `Top-20%`
           relative score alerts) paired with contemporaneous market surveillance, rather than standalone binary triggers.
        """
    )

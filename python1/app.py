import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VC Intelligence Platform",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CUSTOM CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

:root {
    --bg: #0a0a0f;
    --bg2: #11111a;
    --bg3: #1a1a28;
    --accent: #c8f135;
    --accent2: #7b61ff;
    --accent3: #ff6b35;
    --text: #e8e8f0;
    --muted: #6b6b85;
    --border: rgba(200,241,53,0.15);
}

html, body, [class*="css"] {
    font-family: 'DM Mono', monospace !important;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

[data-testid="stSidebar"] {
    background: var(--bg2) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

.main .block-container {
    background: var(--bg) !important;
    padding: 2rem 2.5rem !important;
    max-width: 1400px !important;
}

.hero-header {
    background: linear-gradient(135deg, #0a0a0f 0%, #1a1a28 50%, #0a0a0f 100%);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%; left: -10%;
    width: 40%; height: 200%;
    background: radial-gradient(ellipse, rgba(200,241,53,0.06) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Syne', sans-serif !important;
    font-size: 2.8rem; font-weight: 800;
    color: var(--accent) !important;
    letter-spacing: -0.03em; line-height: 1; margin: 0;
}
.hero-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem; color: var(--muted);
    letter-spacing: 0.15em; text-transform: uppercase; margin-top: 0.5rem;
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem; margin-bottom: 2rem;
}
.metric-card {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 4px; padding: 1.5rem;
    position: relative; overflow: hidden;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: rgba(200,241,53,0.4); }
.metric-card::after {
    content: ''; position: absolute;
    bottom: 0; left: 0; right: 0; height: 2px;
    background: var(--accent); opacity: 0.5;
}
.metric-label {
    font-size: 0.65rem; letter-spacing: 0.12em;
    text-transform: uppercase; color: var(--muted); margin-bottom: 0.5rem;
}
.metric-value {
    font-family: 'Syne', sans-serif !important;
    font-size: 2rem; font-weight: 700;
    color: var(--accent); line-height: 1;
}
.metric-delta { font-size: 0.7rem; color: var(--muted); margin-top: 0.3rem; }

.section-header {
    font-family: 'Syne', sans-serif !important;
    font-size: 0.7rem; font-weight: 600;
    letter-spacing: 0.2em; text-transform: uppercase;
    color: var(--accent);
    border-left: 3px solid var(--accent);
    padding-left: 0.75rem;
    margin-bottom: 1rem; margin-top: 2rem;
}

[data-testid="stTabs"] [role="tab"] {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.1em !important;
    color: var(--muted) !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}

hr { border-color: var(--border) !important; }
#MainMenu, footer, header { visibility: hidden; }
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--muted); border-radius: 2px; }
</style>
""", unsafe_allow_html=True)

# ─── PLOTLY THEME ────────────────────────────────────────────────────────────
PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(17,17,26,0)",
    plot_bgcolor="rgba(17,17,26,0)",
    font=dict(family="DM Mono, monospace", color="#e8e8f0", size=11),
    colorway=["#c8f135", "#7b61ff", "#ff6b35", "#00d4aa", "#ff4d8d", "#ffd166"],
    margin=dict(l=10, r=10, t=30, b=10),
    xaxis=dict(gridcolor="rgba(200,241,53,0.08)", zeroline=False, showline=False),
    yaxis=dict(gridcolor="rgba(200,241,53,0.08)", zeroline=False, showline=False),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(200,241,53,0.2)", borderwidth=1),
)

# ─── DATA LOADING ────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("investments_VC.csv", encoding="latin-1", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    df["funding_total_usd"] = pd.to_numeric(
        df["funding_total_usd"].astype(str).str.strip().str.strip('"').str.replace(',', '').str.replace(' ', ''),
        errors='coerce'
    ).fillna(0)
    for col in ["status", "country_code", "state_code", "market", "region", "city"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()
    df["founded_year"] = pd.to_numeric(df["founded_year"], errors="coerce")
    df["funding_rounds"] = pd.to_numeric(df["funding_rounds"], errors="coerce")
    df = df[(df["founded_year"].isna()) | ((df["founded_year"] >= 1980) & (df["founded_year"] <= 2015))]
    return df

df = load_data()

# ─── LOAD ML MODEL & RESULTS ─────────────────────────────────────────────────
@st.cache_resource
def load_model():
    if os.path.exists("model.pkl") and os.path.exists("model_assets.pkl"):
        model = joblib.load("model.pkl")
        assets = joblib.load("model_assets.pkl")
        results = joblib.load("model_results.pkl") if os.path.exists("model_results.pkl") else None
        return model, assets, results
    return None, None, None

ml_model, ml_assets, ml_results = load_model()

# ─── SIDEBAR ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p style="font-family:Syne,sans-serif;font-size:1.1rem;font-weight:700;color:#c8f135;letter-spacing:-0.02em;margin-bottom:1.5rem;">FILTERS</p>', unsafe_allow_html=True)
    statuses = sorted([s for s in df["status"].unique() if isinstance(s, str) and s and s != "nan"])
    sel_status = st.multiselect("Company Status", statuses, default=["operating", "acquired"])
    top_countries = df["country_code"].value_counts().head(15).index.tolist()
    sel_countries = st.multiselect("Country", top_countries, default=["USA", "GBR", "CAN", "CHN"])
    year_min = int(df["founded_year"].dropna().min())
    year_max = int(df["founded_year"].dropna().max())
    sel_years = st.slider("Founded Year", year_min, year_max, (2000, 2014))
    top_markets = df["market"].value_counts().head(20).index.tolist()
    sel_markets = st.multiselect("Markets", top_markets, default=[])
    st.markdown("---")
    st.markdown('<p style="font-size:0.65rem;color:#6b6b85;letter-spacing:0.1em;">CRUNCHBASE DATASET<br>54,294 STARTUPS</p>', unsafe_allow_html=True)

# ─── FILTER DATA ─────────────────────────────────────────────────────────────
filtered = df.copy()
if sel_status:
    filtered = filtered[filtered["status"].isin(sel_status)]
if sel_countries:
    filtered = filtered[filtered["country_code"].isin(sel_countries)]
filtered = filtered[
    (filtered["founded_year"].isna()) |
    ((filtered["founded_year"] >= sel_years[0]) & (filtered["founded_year"] <= sel_years[1]))
]
if sel_markets:
    filtered = filtered[filtered["market"].isin(sel_markets)]

# ─── HERO HEADER ─────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div class="hero-title">VC INTELLIGENCE</div>
    <div class="hero-sub">Startup Investment Analytics Platform · Crunchbase Dataset</div>
</div>
""", unsafe_allow_html=True)

# ─── KPI CARDS ───────────────────────────────────────────────────────────────
total_companies = len(filtered)
total_funding = filtered["funding_total_usd"].sum()
avg_funding = filtered[filtered["funding_total_usd"] > 0]["funding_total_usd"].mean()
total_acquired = len(filtered[filtered["status"] == "acquired"])
acq_rate = (total_acquired / total_companies * 100) if total_companies > 0 else 0

def fmt_large(n):
    if n >= 1e9: return f"${n/1e9:.1f}B"
    if n >= 1e6: return f"${n/1e6:.1f}M"
    if n >= 1e3: return f"${n/1e3:.0f}K"
    return f"${n:.0f}"

st.markdown(f"""
<div class="metric-grid">
    <div class="metric-card">
        <div class="metric-label">Total Companies</div>
        <div class="metric-value">{total_companies:,}</div>
        <div class="metric-delta">in filtered view</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Total Funding</div>
        <div class="metric-value">{fmt_large(total_funding)}</div>
        <div class="metric-delta">cumulative capital</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Avg Funding</div>
        <div class="metric-value">{fmt_large(avg_funding)}</div>
        <div class="metric-delta">per funded company</div>
    </div>
    <div class="metric-card">
        <div class="metric-label">Acquisition Rate</div>
        <div class="metric-value">{acq_rate:.1f}%</div>
        <div class="metric-delta">{total_acquired:,} companies acquired</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── TABS ────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "MARKET OVERVIEW",
    "GEO ANALYSIS",
    "FUNDING DEEP DIVE",
    "MODEL PERFORMANCE",
    "PREDICTOR"
])

# ════════════════════════════════════════════════════════════
# TAB 1: MARKET OVERVIEW
# ════════════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown('<div class="section-header">STARTUPS FOUNDED PER YEAR</div>', unsafe_allow_html=True)
        yearly = filtered[filtered["founded_year"].notna()].groupby("founded_year").agg(
            count=("name", "count"),
            total_funding=("funding_total_usd", "sum")
        ).reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=yearly["founded_year"], y=yearly["count"],
            name="# Companies", marker_color="#c8f135", opacity=0.85, marker_line_width=0), secondary_y=False)
        fig.add_trace(go.Scatter(x=yearly["founded_year"], y=yearly["total_funding"] / 1e6,
            name="Funding ($M)", mode="lines+markers",
            line=dict(color="#7b61ff", width=2), marker=dict(size=4)), secondary_y=True)
        fig.update_layout(**PLOT_LAYOUT, height=320, showlegend=True)
        fig.update_layout(legend=dict(orientation="h", y=1.1))
        fig.update_yaxes(title_text="Companies", secondary_y=False,
                         gridcolor="rgba(200,241,53,0.08)", color="#6b6b85", title_font_size=10)
        fig.update_yaxes(title_text="Funding ($M)", secondary_y=True,
                         gridcolor="rgba(0,0,0,0)", color="#6b6b85", title_font_size=10)
        st.plotly_chart(fig, width="stretch")

    with col2:
        st.markdown('<div class="section-header">STATUS BREAKDOWN</div>', unsafe_allow_html=True)
        status_counts = filtered["status"].value_counts().head(5)
        fig2 = go.Figure(go.Pie(
            labels=status_counts.index, values=status_counts.values, hole=0.65,
            marker=dict(colors=["#c8f135", "#7b61ff", "#ff6b35", "#00d4aa", "#ff4d8d"],
                        line=dict(color="#0a0a0f", width=2)),
            textfont=dict(family="DM Mono", size=10), textinfo="label+percent",
        ))
        fig2.update_layout(**PLOT_LAYOUT, height=320,
                           annotations=[dict(text=f"{total_companies:,}<br><span style='font-size:10px'>total</span>",
                                            x=0.5, y=0.5, showarrow=False,
                                            font=dict(size=18, color="#c8f135", family="Syne"))])
        st.plotly_chart(fig2, width="stretch")

    st.markdown('<div class="section-header">TOP MARKETS BY COMPANY COUNT</div>', unsafe_allow_html=True)
    top_mkts = filtered["market"].value_counts().head(15).reset_index()
    top_mkts.columns = ["market", "count"]
    fig3 = go.Figure(go.Bar(
        x=top_mkts["count"], y=top_mkts["market"], orientation="h",
        marker=dict(color=top_mkts["count"],
                    colorscale=[[0, "#1a1a28"], [1, "#c8f135"]], showscale=False),
        text=top_mkts["count"].apply(lambda x: f"{x:,}"),
        textposition="outside", textfont=dict(size=10, color="#6b6b85"),
    ))
    fig3.update_layout(**PLOT_LAYOUT, height=420)
    fig3.update_layout(yaxis=dict(autorange="reversed", gridcolor="rgba(0,0,0,0)"),
                       xaxis=dict(gridcolor="rgba(200,241,53,0.06)"))
    st.plotly_chart(fig3, width="stretch")

# ════════════════════════════════════════════════════════════
# TAB 2: GEO ANALYSIS
# ════════════════════════════════════════════════════════════
with tab2:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">COMPANIES BY COUNTRY</div>', unsafe_allow_html=True)
        country_data = filtered.groupby("country_code").agg(
            count=("name", "count"), funding=("funding_total_usd", "sum")
        ).reset_index().sort_values("count", ascending=False).head(20)
        fig4 = go.Figure(go.Bar(
            x=country_data["country_code"], y=country_data["count"],
            marker=dict(color=country_data["count"],
                        colorscale=[[0, "#1a1a28"], [0.5, "#7b61ff"], [1, "#c8f135"]], showscale=False),
            text=country_data["count"].apply(lambda x: f"{x:,}"),
            textposition="outside", textfont=dict(size=9, color="#6b6b85"),
        ))
        fig4.update_layout(**PLOT_LAYOUT, height=340)
        st.plotly_chart(fig4, width="stretch")

    with col2:
        st.markdown('<div class="section-header">TOTAL FUNDING BY COUNTRY ($M)</div>', unsafe_allow_html=True)
        funding_country = country_data.sort_values("funding", ascending=False).head(15)
        fig5 = go.Figure(go.Bar(
            x=funding_country["country_code"], y=funding_country["funding"] / 1e6,
            marker=dict(color=funding_country["funding"],
                        colorscale=[[0, "#1a1a28"], [0.5, "#ff6b35"], [1, "#c8f135"]], showscale=False),
            text=(funding_country["funding"] / 1e6).apply(lambda x: f"${x:,.0f}M"),
            textposition="outside", textfont=dict(size=9, color="#6b6b85"),
        ))
        fig5.update_layout(**PLOT_LAYOUT, height=340)
        st.plotly_chart(fig5, width="stretch")

    st.markdown('<div class="section-header">TOP CITIES BY STARTUP DENSITY</div>', unsafe_allow_html=True)
    city_data = filtered.groupby(["city", "country_code"]).agg(
        count=("name", "count"), funding=("funding_total_usd", "sum")
    ).reset_index().sort_values("count", ascending=False).head(20)
    city_data["label"] = city_data["city"] + " (" + city_data["country_code"] + ")"
    fig6 = go.Figure(go.Scatter(
        x=city_data["count"], y=city_data["funding"] / 1e6,
        mode="markers+text",
        marker=dict(
            size=city_data["count"] / city_data["count"].max() * 40 + 8,
            color=city_data["funding"],
            colorscale=[[0, "#1a1a28"], [0.5, "#7b61ff"], [1, "#c8f135"]],
            showscale=True,
            colorbar=dict(title="Funding", tickfont=dict(size=9), len=0.6),
            line=dict(color="#0a0a0f", width=1), opacity=0.85,
        ),
        text=city_data["label"], textposition="top center",
        textfont=dict(size=8, color="#6b6b85"),
    ))
    fig6.update_layout(**PLOT_LAYOUT, height=400,
                       xaxis_title="Number of Companies", yaxis_title="Total Funding ($M)")
    st.plotly_chart(fig6, width="stretch")

# ════════════════════════════════════════════════════════════
# TAB 3: FUNDING DEEP DIVE
# ════════════════════════════════════════════════════════════
with tab3:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-header">FUNDING ROUNDS DISTRIBUTION</div>', unsafe_allow_html=True)
        rounds_dist = filtered["funding_rounds"].dropna().value_counts().sort_index().head(10).reset_index()
        rounds_dist.columns = ["rounds", "count"]
        fig7 = go.Figure(go.Bar(
            x=rounds_dist["rounds"].astype(str), y=rounds_dist["count"],
            marker=dict(color="#7b61ff", opacity=0.85, line=dict(width=0)),
            text=rounds_dist["count"].apply(lambda x: f"{x:,}"),
            textposition="outside", textfont=dict(size=10, color="#6b6b85"),
        ))
        fig7.update_layout(**PLOT_LAYOUT, height=320,
                           xaxis_title="Number of Rounds", yaxis_title="Companies")
        st.plotly_chart(fig7, width="stretch")

    with col2:
        st.markdown('<div class="section-header">FUNDING DISTRIBUTION (LOG SCALE)</div>', unsafe_allow_html=True)
        fund_pos = filtered[filtered["funding_total_usd"] > 1000]["funding_total_usd"]
        fig8 = go.Figure(go.Histogram(
            x=np.log10(fund_pos), nbinsx=50,
            marker=dict(color="#ff6b35", opacity=0.8, line=dict(width=0)),
        ))
        fig8.update_layout(**PLOT_LAYOUT, height=320,
                           xaxis_title="Log₁₀(Funding USD)", yaxis_title="Count")
        fig8.add_vline(x=np.log10(fund_pos.median()), line_dash="dash",
                       line_color="#c8f135", annotation_text="median",
                       annotation_font=dict(size=9, color="#c8f135"))
        st.plotly_chart(fig8, width="stretch")

    st.markdown('<div class="section-header">TOP 20 FUNDED COMPANIES</div>', unsafe_allow_html=True)
    top20 = filtered[filtered["funding_total_usd"] > 0].nlargest(20, "funding_total_usd")[
        ["name", "market", "country_code", "status", "funding_total_usd", "funding_rounds"]
    ].copy()
    top20["funding_total_usd"] = top20["funding_total_usd"].apply(lambda x: fmt_large(x))
    top20.columns = ["Company", "Market", "Country", "Status", "Total Funding", "Rounds"]
    st.dataframe(top20, width="stretch", hide_index=True, height=380)

    st.markdown('<div class="section-header">AVG FUNDING BY MARKET (TOP 15)</div>', unsafe_allow_html=True)
    market_fund = filtered[filtered["funding_total_usd"] > 0].groupby("market").agg(
        avg_funding=("funding_total_usd", "mean"),
        count=("name", "count"),
    ).reset_index()
    market_fund = market_fund[market_fund["count"] >= 20].sort_values("avg_funding", ascending=False).head(15)
    fig9 = go.Figure(go.Bar(
        x=market_fund["market"], y=market_fund["avg_funding"] / 1e6,
        marker=dict(color=market_fund["avg_funding"],
                    colorscale=[[0, "#7b61ff"], [1, "#c8f135"]], showscale=False, line=dict(width=0)),
        text=(market_fund["avg_funding"] / 1e6).apply(lambda x: f"${x:.1f}M"),
        textposition="outside", textfont=dict(size=9, color="#6b6b85"),
    ))
    fig9.update_layout(**PLOT_LAYOUT, height=360,
                       xaxis_tickangle=-35, yaxis_title="Avg Funding ($M)")
    st.plotly_chart(fig9, width="stretch")

# ════════════════════════════════════════════════════════════
# TAB 4: MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">MODEL PERFORMANCE ANALYSIS</div>', unsafe_allow_html=True)

    if ml_results is None:
        st.warning("Model results not found. Run `python train_model.py` first.")
    else:
        r = ml_results

        # ─── Best Model Banner ───────────────────────────────────────────
        best = r["best_model_name"]
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#0a1a0a,#1a2a1a);border:2px solid #c8f135;
                    border-radius:8px;padding:1.5rem 2rem;margin-bottom:2rem;text-align:center;">
            <span style="font-family:DM Mono,monospace;font-size:0.7rem;color:#6b6b85;
                 letter-spacing:0.15em;">BEST PERFORMING MODEL</span><br>
            <span style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;
                         color:#c8f135;">{best}</span>
        </div>
        """, unsafe_allow_html=True)

        # ─── Comparison Table ────────────────────────────────────────────
        st.markdown('<div class="section-header">MODEL COMPARISON TABLE</div>', unsafe_allow_html=True)
        comparison_data = {
            "Metric": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            "Logistic Regression": [
                f"{r['lr_acc']:.4f}", f"{r['lr_prec']:.4f}",
                f"{r['lr_rec']:.4f}", f"{r['lr_f1']:.4f}", f"{r['lr_auc']:.4f}"
            ],
            "Random Forest": [
                f"{r['rf_acc']:.4f}", f"{r['rf_prec']:.4f}",
                f"{r['rf_rec']:.4f}", f"{r['rf_f1']:.4f}", f"{r['rf_auc']:.4f}"
            ],
        }
        comp_df = pd.DataFrame(comparison_data)
        st.dataframe(comp_df, width="stretch", hide_index=True)

        # ─── Metric Bar Chart Comparison ─────────────────────────────────
        metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        lr_vals = [r['lr_acc'], r['lr_prec'], r['lr_rec'], r['lr_f1'], r['lr_auc']]
        rf_vals = [r['rf_acc'], r['rf_prec'], r['rf_rec'], r['rf_f1'], r['rf_auc']]

        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(name="Logistic Regression", x=metrics, y=lr_vals,
                                   marker_color="#7b61ff", opacity=0.85))
        fig_comp.add_trace(go.Bar(name="Random Forest", x=metrics, y=rf_vals,
                                   marker_color="#c8f135", opacity=0.85))
        fig_comp.update_layout(**PLOT_LAYOUT, height=350, barmode="group")
        fig_comp.update_yaxes(range=[0, 1.1], title="Score", gridcolor="rgba(200,241,53,0.08)")
        fig_comp.update_layout(legend=dict(orientation="h", y=1.1, bgcolor="rgba(0,0,0,0)", bordercolor="rgba(200,241,53,0.2)", borderwidth=1))
        st.plotly_chart(fig_comp, width="stretch")

        # ─── ROC Curves ──────────────────────────────────────────────────
        st.markdown('<div class="section-header">ROC CURVES</div>', unsafe_allow_html=True)
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(
            x=r["lr_fpr"], y=r["lr_tpr"], mode="lines",
            name=f"Logistic Regression (AUC={r['lr_auc']:.3f})",
            line=dict(color="#7b61ff", width=2)
        ))
        fig_roc.add_trace(go.Scatter(
            x=r["rf_fpr"], y=r["rf_tpr"], mode="lines",
            name=f"Random Forest (AUC={r['rf_auc']:.3f})",
            line=dict(color="#c8f135", width=2)
        ))
        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            name="Random Classifier",
            line=dict(color="#6b6b85", width=1, dash="dash")
        ))
        fig_roc.update_layout(**PLOT_LAYOUT, height=400,
                              xaxis_title="False Positive Rate",
                              yaxis_title="True Positive Rate")
        fig_roc.update_layout(legend=dict(orientation="h", y=-0.2, bgcolor="rgba(0,0,0,0)", bordercolor="rgba(200,241,53,0.2)", borderwidth=1))
        st.plotly_chart(fig_roc, width="stretch")

        # ─── Confusion Matrices ──────────────────────────────────────────
        st.markdown('<div class="section-header">CONFUSION MATRICES</div>', unsafe_allow_html=True)
        cm_col1, cm_col2 = st.columns(2)

        def plot_cm(cm_data, title, color):
            cm = np.array(cm_data)
            labels = ["Closed (Fail)", "Acquired (Success)"]
            fig_cm = go.Figure(go.Heatmap(
                z=cm, x=labels, y=labels,
                colorscale=[[0, "#0a0a0f"], [1, color]],
                showscale=False,
                text=cm, texttemplate="%{text}",
                textfont=dict(size=18, family="Syne", color="#e8e8f0"),
            ))
            fig_cm.update_layout(**PLOT_LAYOUT, height=300, title=title,
                                 xaxis_title="Predicted", yaxis_title="Actual")
            fig_cm.update_xaxes(gridcolor="rgba(0,0,0,0)")
            fig_cm.update_yaxes(gridcolor="rgba(0,0,0,0)")
            return fig_cm

        with cm_col1:
            st.plotly_chart(plot_cm(r["lr_cm"], "Logistic Regression", "#7b61ff"),
                           width="stretch")
        with cm_col2:
            st.plotly_chart(plot_cm(r["rf_cm"], "Random Forest", "#c8f135"),
                           width="stretch")

        # ─── Feature Importance ──────────────────────────────────────────
        st.markdown('<div class="section-header">FEATURE IMPORTANCE (RANDOM FOREST)</div>', unsafe_allow_html=True)
        fi = r["feature_importance"]
        fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"])
        fi_df = fi_df.sort_values("Importance", ascending=True)
        fig_fi = go.Figure(go.Bar(
            x=fi_df["Importance"], y=fi_df["Feature"], orientation="h",
            marker=dict(color=fi_df["Importance"],
                        colorscale=[[0, "#1a1a28"], [1, "#c8f135"]], showscale=False),
            text=fi_df["Importance"].apply(lambda x: f"{x:.4f}"),
            textposition="outside", textfont=dict(size=10, color="#6b6b85"),
        ))
        fig_fi.update_layout(**PLOT_LAYOUT, height=380,
                             xaxis_title="Importance Score")
        fig_fi.update_yaxes(gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_fi, width="stretch")

        # ─── Correlation Heatmap ─────────────────────────────────────────
        st.markdown('<div class="section-header">FEATURE CORRELATION HEATMAP</div>', unsafe_allow_html=True)
        st.markdown('<p style="font-size:0.75rem;color:#6b6b85;margin-bottom:1rem;">Shows correlation between features and the target variable (1=Acquired/Success, 0=Closed/Fail). Used for feature selection.</p>', unsafe_allow_html=True)

        corr_cols = r["corr_columns"]
        corr_dict = r["corr_matrix"]
        corr_vals = [[corr_dict[col1][col2] for col2 in corr_cols] for col1 in corr_cols]

        fig_heat = go.Figure(go.Heatmap(
            z=corr_vals, x=corr_cols, y=corr_cols,
            colorscale=[
                [0.0, "#ff4444"], [0.5, "#0a0a0f"], [1.0, "#c8f135"]
            ],
            zmid=0, zmin=-1, zmax=1,
            text=[[f"{v:.2f}" for v in row] for row in corr_vals],
            texttemplate="%{text}",
            textfont=dict(size=9, color="#e8e8f0"),
            showscale=True,
            colorbar=dict(
                title="Correlation",
                tickfont=dict(size=9, color="#e8e8f0"),
                len=0.8,
            ),
        ))
        fig_heat.update_layout(**PLOT_LAYOUT, height=500)
        fig_heat.update_xaxes(tickangle=-35, gridcolor="rgba(0,0,0,0)")
        fig_heat.update_yaxes(gridcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_heat, width="stretch")

# ════════════════════════════════════════════════════════════
# TAB 5: PREDICTOR
# ════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">STARTUP SUCCESS PREDICTOR</div>', unsafe_allow_html=True)
    st.markdown(
        '<p style="font-size:0.8rem;color:#6b6b85;margin-bottom:1.5rem;">'
        'Fill in the form below and click <strong style="color:#c8f135;">Predict</strong> '
        'to see if a startup is likely to be acquired (Success) or closed (Fail).'
        '</p>', unsafe_allow_html=True
    )

    if ml_model is None or ml_assets is None:
        st.warning("Model not found. Run `python train_model.py` first to generate model files.")
    else:
        le_market = ml_assets["le_market"]
        le_country = ml_assets["le_country"]
        le_state = ml_assets["le_state"]
        pred_top_markets = ml_assets["top_markets"]
        pred_top_countries = ml_assets["top_countries"]
        pred_top_states = ml_assets["top_states"]

        # Manual input defaults
        d_market = "Software"
        d_country = "USA"
        d_state = "CA"
        d_funding = 1_000_000
        d_rounds = 2
        d_year = 2012
        d_seed = False
        d_venture = False
        d_angel = False
        d_round_a = False
        d_round_b = False

        sorted_markets = sorted(pred_top_markets)
        sorted_countries = sorted(pred_top_countries)
        sorted_states = sorted(pred_top_states)

        with st.form("prediction_form"):
            st.markdown('<p style="font-family:Syne,sans-serif;font-size:1rem;font-weight:700;color:#c8f135;margin-bottom:1rem;">COMPANY DETAILS</p>', unsafe_allow_html=True)

            col1, col2, col3 = st.columns(3)
            with col1:
                pred_market = st.selectbox("Market / Industry", sorted_markets,
                    index=sorted_markets.index(d_market) if d_market in sorted_markets else 0)
                pred_funding = st.number_input("Total Funding (USD)", min_value=0,
                    max_value=50_000_000_000, value=d_funding, step=100_000, format="%d")
            with col2:
                pred_country = st.selectbox("Country Code", sorted_countries,
                    index=sorted_countries.index(d_country) if d_country in sorted_countries else 0)
                pred_rounds = st.number_input("Number of Funding Rounds", min_value=0,
                    max_value=20, value=d_rounds, step=1)
            with col3:
                pred_state = st.selectbox("State / Region", sorted_states,
                    index=sorted_states.index(d_state) if d_state in sorted_states else 0)
                pred_year = st.number_input("Founded Year", min_value=1980,
                    max_value=2025, value=d_year, step=1)

            st.markdown('<p style="font-family:Syne,sans-serif;font-size:1rem;font-weight:700;color:#c8f135;margin-top:1.5rem;margin-bottom:1rem;">FUNDING TYPES RECEIVED</p>', unsafe_allow_html=True)
            fc1, fc2, fc3, fc4, fc5 = st.columns(5)
            with fc1: has_seed = st.checkbox("Seed Funding", value=d_seed)
            with fc2: has_venture = st.checkbox("Venture Capital", value=d_venture)
            with fc3: has_angel = st.checkbox("Angel Investment", value=d_angel)
            with fc4: has_round_a = st.checkbox("Round A", value=d_round_a)
            with fc5: has_round_b = st.checkbox("Round B", value=d_round_b)

            st.markdown("---")
            submitted = st.form_submit_button("Predict", use_container_width=True)

        if submitted:
            market_clean = pred_market if pred_market in le_market.classes_ else "Other"
            country_clean = pred_country if pred_country in le_country.classes_ else "Other"
            state_clean = pred_state if pred_state in le_state.classes_ else "Other"

            market_enc = le_market.transform([market_clean])[0]
            country_enc = le_country.transform([country_clean])[0]
            state_enc = le_state.transform([state_clean])[0]

            features = np.array([[
                pred_funding, pred_rounds, pred_year,
                market_enc, country_enc, state_enc,
                int(has_seed), int(has_venture), int(has_angel),
                int(has_round_a), int(has_round_b),
            ]])

            prediction = ml_model.predict(features)[0]
            probabilities = ml_model.predict_proba(features)[0]
            confidence = probabilities[prediction] * 100

            st.markdown("<br>", unsafe_allow_html=True)

            if prediction == 1:
                st.markdown(f"""
                <div style="background:linear-gradient(135deg,#0a2a0a 0%,#1a3a1a 100%);
                            border:2px solid #00ff88;border-radius:8px;padding:2.5rem;
                            text-align:center;margin:1rem 0;">
                    <div style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;
                                color:#00ff88;margin-bottom:0.5rem;">SUCCESS</div>
                    <div style="font-family:Syne,sans-serif;font-size:1.2rem;color:#00ff88;opacity:0.8;">
                        Likely to be Acquired</div>
                    <div style="margin-top:1.5rem;padding:0.75rem 2rem;
                                background:rgba(0,255,136,0.1);border-radius:4px;display:inline-block;">
                        <span style="font-family:DM Mono,monospace;font-size:0.85rem;color:#6b6b85;">CONFIDENCE</span><br>
                        <span style="font-family:Syne,sans-serif;font-size:2rem;font-weight:700;
                                     color:#00ff88;">{confidence:.1f}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background:linear-gradient(135deg,#2a0a0a 0%,#3a1a1a 100%);
                            border:2px solid #ff4444;border-radius:8px;padding:2.5rem;
                            text-align:center;margin:1rem 0;">
                    <div style="font-family:Syne,sans-serif;font-size:2rem;font-weight:800;
                                color:#ff4444;margin-bottom:0.5rem;">FAIL</div>
                    <div style="font-family:Syne,sans-serif;font-size:1.2rem;color:#ff4444;opacity:0.8;">
                        Likely to Close</div>
                    <div style="margin-top:1.5rem;padding:0.75rem 2rem;
                                background:rgba(255,68,68,0.1);border-radius:4px;display:inline-block;">
                        <span style="font-family:DM Mono,monospace;font-size:0.85rem;color:#6b6b85;">CONFIDENCE</span><br>
                        <span style="font-family:Syne,sans-serif;font-size:2rem;font-weight:700;
                                     color:#ff4444;">{confidence:.1f}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">PROBABILITY BREAKDOWN</div>', unsafe_allow_html=True)
            prob_col1, prob_col2 = st.columns(2)
            with prob_col1:
                fig_prob = go.Figure(go.Bar(
                    x=["Closed (Fail)", "Acquired (Success)"],
                    y=[probabilities[0] * 100, probabilities[1] * 100],
                    marker=dict(color=["#ff4444", "#00ff88"], line=dict(width=0)),
                    text=[f"{probabilities[0]*100:.1f}%", f"{probabilities[1]*100:.1f}%"],
                    textposition="outside",
                    textfont=dict(size=14, color="#e8e8f0", family="Syne"),
                ))
                fig_prob.update_layout(**PLOT_LAYOUT, height=280)
                fig_prob.update_yaxes(title_text="Probability (%)", range=[0, 110],
                                      gridcolor="rgba(200,241,53,0.08)")
                st.plotly_chart(fig_prob, width="stretch")

            with prob_col2:
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probabilities[1] * 100,
                    title={"text": "Success Probability",
                           "font": {"size": 14, "color": "#6b6b85", "family": "DM Mono"}},
                    number={"suffix": "%",
                            "font": {"size": 32, "color": "#c8f135", "family": "Syne"}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#6b6b85"},
                        "bar": {"color": "#c8f135"},
                        "bgcolor": "#1a1a28",
                        "borderwidth": 1,
                        "bordercolor": "rgba(200,241,53,0.2)",
                        "steps": [
                            {"range": [0, 40], "color": "rgba(255,68,68,0.15)"},
                            {"range": [40, 60], "color": "rgba(255,209,102,0.15)"},
                            {"range": [60, 100], "color": "rgba(0,255,136,0.15)"},
                        ],
                        "threshold": {
                            "line": {"color": "#c8f135", "width": 3},
                            "thickness": 0.8, "value": probabilities[1] * 100,
                        },
                    },
                ))
                fig_gauge.update_layout(**PLOT_LAYOUT, height=280)
                st.plotly_chart(fig_gauge, width="stretch")

            st.markdown(
                '<p style="font-size:0.7rem;color:#6b6b85;letter-spacing:0.08em;text-align:center;margin-top:1rem;">'
                'Model: Random Forest · Trained on Crunchbase Dataset · Predicts Acquired vs Closed'
                '</p>', unsafe_allow_html=True
            )

# ─── FOOTER ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="font-size:0.65rem;color:#6b6b85;letter-spacing:0.1em;text-align:center;">'
    'VC INTELLIGENCE PLATFORM · CRUNCHBASE STARTUP INVESTMENTS DATASET · 54,294 COMPANIES'
    '</p>', unsafe_allow_html=True
)
"""Shared loaders and styling for the Streamlit app. Everything heavy is cached."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA, DATA_PATH, MODEL_DIR, REPORT_DIR, SPLIT  # noqa: E402

PALETTE = {"churn": "#c0392b", "keep": "#2b6cb0", "muted": "#8a94a6", "ok": "#2f855a", "warn": "#b7791f"}
TIER_COLORS = {"Low": "#2f855a", "Medium": "#b7791f", "High": "#dd6b20", "Critical": "#c0392b"}
TIER_ORDER = ["Low", "Medium", "High", "Critical"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&family=IBM+Plex+Mono:wght@600;700&display=swap');

:root {
  --navy: #080C16;
  --sidebar: #101624;
  --surface: #151D2E;
  --surface-2: #1A2438;
  --indigo: #6366F1;
  --cyan: #22D3EE;
  --emerald: #10B981;
  --amber: #F59E0B;
  --rose: #F43F5E;
  --text: #F1F5F9;
  --muted: #94A3B8;
  --border: #263247;
}

html, body, [class*="stApp"] { font-family: 'Inter', sans-serif; color: var(--text) !important; }
[data-testid="stAppViewContainer"] { background: var(--navy); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMain"] { background: radial-gradient(circle at 85% 0%, rgba(99,102,241,.10), transparent 22%), var(--navy); }
.block-container { max-width: 1280px; padding: 1.25rem 2rem 3rem; }

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #111827 0%, #0D1320 100%);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"]:before {
  content: "ChurnIQ";
  display: block;
  height: 54px;
  padding: 16px 20px 10px;
  font-family: 'Plus Jakarta Sans', sans-serif;
  font-size: 20px;
  font-weight: 800;
  letter-spacing: -.5px;
  color: #F8FAFC;
  border-bottom: 1px solid rgba(38,50,71,.72);
  margin-bottom: 8px;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }
[data-testid="stSidebarNav"] { padding-top: 6px; }
[data-testid="stSidebarNav"] a {
  height: 42px;
  margin: 3px 10px;
  padding: 8px 12px;
  border-radius: 10px;
  border: 1px solid transparent;
  transition: all .18s ease;
}
[data-testid="stSidebarNav"] a:hover { background: rgba(99,102,241,.10); border-color: rgba(99,102,241,.18); }
[data-testid="stSidebarNav"] a[aria-current="page"] {
  background: linear-gradient(90deg, rgba(99,102,241,.24), rgba(34,211,238,.07));
  border-left: 3px solid var(--cyan);
  border-radius: 8px;
}

h1, h2, h3, h4 { font-family: 'Plus Jakarta Sans', sans-serif !important; color: var(--text) !important; }
h1 { font-size: 32px !important; font-weight: 800 !important; letter-spacing: -.8px; }
h2 { font-size: 22px !important; font-weight: 700 !important; }
h3 { font-size: 18px !important; font-weight: 700 !important; }
p, label, span, li, small { color: var(--text); }
[data-testid="stMarkdownContainer"] p { color: #CBD5E1; line-height: 1.65; }
[data-testid="stMarkdownContainer"] strong, [data-testid="stMarkdownContainer"] b { color: var(--text); }
[data-testid="stCaptionContainer"] { color: var(--muted) !important; font-size: 13px; }

.brand-eyebrow { color: #A5B4FC !important; font-size: 12px; font-weight: 700; letter-spacing: 1.4px; text-transform: uppercase; }
.hero-panel {
  position: relative;
  overflow: hidden;
  background: linear-gradient(135deg, rgba(99,102,241,.16), rgba(34,211,238,.05));
  border: 1px solid rgba(129,140,248,.20);
  border-radius: 18px;
  padding: 24px 26px;
  margin-bottom: 18px;
}
.hero-panel:after { content:""; position:absolute; width:220px; height:220px; right:-70px; top:-130px; border-radius:50%; background:rgba(34,211,238,.08); filter:blur(4px); }
.hero-title { font-family:'Plus Jakarta Sans',sans-serif; font-size:32px; font-weight:800; color:#F8FAFC !important; letter-spacing:-.8px; }
.hero-subtitle { color:#A9B4C7 !important; font-size:15px; margin-top:6px; }

.kpi-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin:18px 0 22px; }
.kpi-card {
  min-height:140px;
  background: linear-gradient(145deg, rgba(21,29,46,.98), rgba(16,22,36,.98));
  border:1px solid var(--border);
  border-radius:16px;
  padding:20px;
  box-shadow:0 14px 34px rgba(0,0,0,.22);
  transition:transform .18s ease,border-color .18s ease,box-shadow .18s ease;
}
.kpi-card:hover { transform:translateY(-3px); border-color:rgba(99,102,241,.55); box-shadow:0 16px 38px rgba(99,102,241,.12); }
.kpi-label { color:var(--muted) !important; font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.7px; }
.kpi-value { font-family:'IBM Plex Mono',monospace; color:#F8FAFC !important; font-size:34px; font-weight:700; margin-top:10px; line-height:1.1; }
.kpi-detail { color:#A9B4C7 !important; font-size:12px; margin-top:10px; }
.kpi-indigo { border-top:3px solid var(--indigo); }
.kpi-rose { border-top:3px solid var(--rose); }
.kpi-amber { border-top:3px solid var(--amber); }
.kpi-cyan { border-top:3px solid var(--cyan); }

[data-testid="stMetric"] {
  background:linear-gradient(145deg,var(--surface),#111827);
  border:1px solid var(--border);
  border-radius:16px;
  padding:18px 20px;
  min-height:118px;
  box-shadow:0 12px 28px rgba(0,0,0,.20);
}
[data-testid="stMetricLabel"] p { color:#A9B4C7 !important; font-size:.82rem; font-weight:700; }
[data-testid="stMetricValue"] > div { color:#F8FAFC !important; font-family:'IBM Plex Mono',monospace; font-size:1.85rem; }
[data-testid="stMetricDelta"] *, [data-testid="stMetricDelta"] p { color:#CBD5E1 !important; }

[data-testid="stDataFrame"] { background:var(--surface); border:1px solid var(--border); border-radius:14px; overflow:hidden; }
[data-testid="stTable"] { background:var(--surface); border:1px solid var(--border); }

div[data-baseweb="input"], div[data-baseweb="select"], div[data-baseweb="textarea"] {
  background:#0F1726 !important;
  border-color:#334155 !important;
  color:#F8FAFC !important;
  border-radius:10px !important;
}
input, textarea, [data-baseweb="select"] *, [role="option"] {
  color:#F8FAFC !important;
  -webkit-text-fill-color:#F8FAFC !important;
  background:transparent !important;
}
input::placeholder, textarea::placeholder { color:#94A3B8 !important; -webkit-text-fill-color:#94A3B8 !important; }
[data-testid="stNumberInput"] button { background:#1E293B !important; color:#F8FAFC !important; border-color:#334155 !important; }
[data-testid="stSelectbox"] div, [data-testid="stMultiSelect"] div { background:#0F1726; color:#F8FAFC; }

[data-testid="stForm"] { background:var(--surface); border:1px solid var(--border); border-radius:16px; padding:20px; }
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label { color:#CBD5E1 !important; }
[data-testid="stButton"] button,
[data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button {
  min-height:44px;
  border-radius:10px;
  border:1px solid #4F46E5;
  background:linear-gradient(135deg,#6366F1,#4F46E5);
  color:#FFFFFF !important;
  font-weight:700;
  box-shadow:0 8px 20px rgba(99,102,241,.20);
  transition:all .18s ease;
}
[data-testid="stButton"] button:hover,
[data-testid="stDownloadButton"] button:hover,
[data-testid="stFormSubmitButton"] button:hover { transform:translateY(-1px); box-shadow:0 12px 26px rgba(99,102,241,.30); }

[data-testid="stAlert"] { background:#111827; color:#F8FAFC; border:1px solid #334155; border-radius:12px; }
[data-testid="stAlert"] * { color:#F8FAFC !important; }
[data-testid="stInfo"] { background:#111827 !important; }
[data-testid="stSuccess"] { border-color:rgba(16,185,129,.35) !important; }

.tier-pill { display:inline-flex; align-items:center; padding:5px 12px; border-radius:999px; color:#FFFFFF !important; font-size:.82rem; font-weight:700; }
.note { color:#A9B4C7 !important; font-size:.88rem; }

[data-testid="stPlotlyChart"] { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:8px; }
hr { border-color:var(--border); }

@media (max-width:900px) { .kpi-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } .block-container{padding:1rem 1.1rem 2rem;} }
@media (max-width:520px) { .kpi-grid { grid-template-columns:1fr; } h1{font-size:26px!important;} .hero-title{font-size:26px;} }
</style>
"""


def style():
    st.markdown(CSS, unsafe_allow_html=True)


def tier_pill(tier: str) -> str:
    color = TIER_COLORS.get(tier, "#94A3B8")
    return f'<span class="tier-pill" style="background:{color}">{tier}</span>'


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(
        '<div class="brand-eyebrow">ChurnIQ Intelligence</div>'
        f'<h1 style="margin-bottom:4px">{title}</h1>'
        + (f'<p style="color:#94A3B8 !important; margin-bottom:18px">{subtitle}</p>' if subtitle else ""),
        unsafe_allow_html=True,
    )


def apply_dark_chart(fig) -> object:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#151D2E",
        font=dict(family="Inter", color="#CBD5E1"),
        title=dict(font=dict(family="Plus Jakarta Sans", size=16, color="#F1F5F9")),
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(font=dict(color="#CBD5E1")),
        hoverlabel=dict(bgcolor="#101624", bordercolor="#263247", font=dict(color="#F1F5F9")),
    )
    fig.update_xaxes(gridcolor="#263247", zerolinecolor="#263247", color="#94A3B8", tickfont=dict(color="#94A3B8"))
    fig.update_yaxes(gridcolor="#263247", zerolinecolor="#263247", color="#94A3B8", tickfont=dict(color="#94A3B8"))
    return fig


@st.cache_resource
def bundle():
    import joblib
    return joblib.load(MODEL_DIR / "churn_pipeline.joblib")


@st.cache_data
def metadata():
    return json.loads((MODEL_DIR / "model_metadata.json").read_text())


@st.cache_data
def scored() -> pd.DataFrame:
    from src.features import add_features
    df = add_features(pd.read_csv(REPORT_DIR / "scored_customers.csv"))
    df["risk_tier"] = pd.Categorical(df["risk_tier"], categories=TIER_ORDER, ordered=True)
    return df


@st.cache_data
def raw_inputs() -> pd.DataFrame:
    """Raw customer rows as the model sees them (no target, no ID), in scoring order."""
    return pd.read_csv(DATA_PATH).drop(columns=list(DATA.id_columns) + [DATA.target])


@st.cache_data
def shap_importance() -> pd.DataFrame:
    return pd.read_csv(REPORT_DIR / "shap_global_importance.csv")


@st.cache_data
def extras() -> dict:
    return json.loads((REPORT_DIR / "extras_summary.json").read_text())


@st.cache_data
def threshold_sweep() -> pd.DataFrame:
    return pd.read_csv(REPORT_DIR / "threshold_analysis.csv")


@st.cache_data
def tuning_summary() -> pd.DataFrame:
    return pd.read_csv(REPORT_DIR / "tuning_summary.csv")


@st.cache_data
def model_comparison() -> pd.DataFrame:
    return pd.read_csv(REPORT_DIR / "model_comparison_validation.csv")


@st.cache_data
def calibration() -> pd.DataFrame:
    return pd.read_csv(REPORT_DIR / "calibration_test.csv")


@st.cache_data
def test_scores() -> pd.DataFrame:
    """Test-split labels and calibrated probabilities, rebuilt with the same split as training."""
    from src.preprocessing import clean, split_data
    cleaned, _ = clean(pd.read_csv(DATA_PATH), DATA)
    _, _, test = split_data(cleaned, DATA.target, SPLIT)
    prob = bundle()["calibrated"].predict_proba(test.drop(columns=DATA.target))[:, 1]
    return pd.DataFrame({"y": test[DATA.target].to_numpy(), "p": prob, "MonthlyCharges": test["MonthlyCharges"].to_numpy()})


@st.cache_resource
def segmenter():
    """Scaler, KMeans and cluster names fitted on the training split, so new customers can be segmented."""
    from src.config import DATA as _D, SPLIT as _S
    from src.preprocessing import clean, split_data
    from src.segmentation import assign_segments, fit_segments, name_segments
    cleaned, _ = clean(pd.read_csv(DATA_PATH), _D)
    train, _, _ = split_data(cleaned, _D.target, _S)
    scaler, km, _, _ = fit_segments(cleaned, train.index)
    ids = assign_segments(cleaned, scaler, km)
    names = name_segments(cleaned, ids)
    return scaler, km, names, cleaned

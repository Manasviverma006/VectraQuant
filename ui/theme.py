"""Design system, CSS styling, reusable HTML components, and Plotly theme for VectraQuant."""

from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go

# ---------------------------------------------------------------------------
# Color tokens — Institutional Quant Terminal palette
# ---------------------------------------------------------------------------
PALETTE = {
    "bg": "#06090F",
    "surface": "#0C1220",
    "surface_2": "#111A2E",
    "surface_3": "#162038",
    "border": "rgba(148, 163, 184, 0.12)",
    "border_strong": "rgba(56, 189, 248, 0.35)",
    "text": "#E6EDF7",
    "text_muted": "#8A9AB8",
    "text_dim": "#5A6B89",
    "accent": "#38BDF8",       # Electric ice — primary brand & focus
    "accent_soft": "rgba(56, 189, 248, 0.12)",
    "indigo": "#818CF8",       # Secondary comparison series
    "emerald": "#10B981",      # Bid / UP / profit / positive
    "emerald_soft": "rgba(16, 185, 129, 0.14)",
    "rose": "#F43F5E",         # Ask / DOWN / drawdown / negative
    "rose_soft": "rgba(244, 63, 94, 0.14)",
    "amber": "#F59E0B",        # FLAT / caution / simulated tag
    "amber_soft": "rgba(245, 158, 11, 0.12)",
    "grid": "rgba(148, 163, 184, 0.08)",
}

PLOTLY_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "modeBarButtonsToRemove": [
        "select2d",
        "lasso2d",
        "autoScale2d",
        "toggleSpikelines",
    ],
}

INSTRUMENT_COLORS = {
    "ALPHATECH": "#38BDF8",
    "NORTHBANK": "#818CF8",
    "GREENENERGY": "#10B981",
    "METALWORKS": "#F59E0B",
    "URBANRETAIL": "#F472B6",
}


def inject_css() -> None:
    """Inject the VectraQuant institutional terminal stylesheet."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --vq-bg: #06090F;
    --vq-surface: #0C1220;
    --vq-surface-2: #111A2E;
    --vq-surface-3: #162038;
    --vq-border: rgba(148, 163, 184, 0.12);
    --vq-border-hover: rgba(56, 189, 248, 0.38);
    --vq-text: #E6EDF7;
    --vq-muted: #8A9AB8;
    --vq-dim: #5A6B89;
    --vq-accent: #38BDF8;
    --vq-emerald: #10B981;
    --vq-rose: #F43F5E;
    --vq-amber: #F59E0B;
    --vq-indigo: #818CF8;
    --vq-radius: 14px;
    --vq-radius-sm: 10px;
}

/* Global canvas */
.stApp {
    background:
        radial-gradient(900px 420px at 8% -4%, rgba(56, 189, 248, 0.08), transparent 60%),
        radial-gradient(760px 380px at 94% 2%, rgba(129, 140, 248, 0.07), transparent 58%),
        var(--vq-bg);
    color: var(--vq-text);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Subtle top chrome cleanup */
header[data-testid="stHeader"] {
    background: rgba(6, 9, 15, 0.72);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(148, 163, 184, 0.06);
}

#MainMenu, footer {
    visibility: hidden;
    height: 0;
}

/* Main container spacing */
.block-container {
    max-width: 1580px;
    padding: 1.15rem 1.8rem 2.75rem 1.8rem;
}

@media (max-width: 768px) {
    .block-container {
        padding: 0.85rem 0.9rem 2rem 0.9rem;
    }
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090E1A 0%, #06090F 100%);
    border-right: 1px solid var(--vq-border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.25rem;
}

[data-testid="stSidebar"] hr {
    border-color: var(--vq-border);
    margin: 1rem 0;
}

/* Headings */
h1, h2, h3, h4 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--vq-text) !important;
    letter-spacing: -0.025em;
}

/* Custom sidebar brand */
.vq-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 4px 2px 10px 2px;
}

.vq-brand-mark {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.22), rgba(129, 140, 248, 0.18));
    border: 1px solid rgba(56, 189, 248, 0.35);
    color: var(--vq-accent);
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 15px;
    box-shadow: 0 0 20px rgba(56, 189, 248, 0.16);
}

.vq-brand-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 20px;
    font-weight: 700;
    letter-spacing: -0.04em;
    color: #F8FAFC;
    line-height: 1.05;
}

.vq-brand-name span {
    color: var(--vq-accent);
}

.vq-brand-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9px;
    letter-spacing: 0.18em;
    color: var(--vq-dim);
    margin-top: 2px;
}

.vq-nav-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.14em;
    color: var(--vq-dim);
    text-transform: uppercase;
    margin: 0.35rem 0 0.45rem 0;
}

/* Sidebar radio turned into sleek nav pills */
[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 5px;
}

[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 9px 12px !important;
    margin: 0 !important;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    cursor: pointer;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: rgba(148, 163, 184, 0.06);
    border-color: rgba(148, 163, 184, 0.12);
}

[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(56, 189, 248, 0.16), rgba(129, 140, 248, 0.08));
    border-color: rgba(56, 189, 248, 0.35);
    box-shadow: inset 3px 0 0 var(--vq-accent);
}

[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 13.5px !important;
    font-weight: 500 !important;
    color: #CBD5E1 !important;
}

[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
    color: #F8FAFC !important;
    font-weight: 600 !important;
}

/* Hide default radio dot circle inside sidebar nav */
[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
    display: none;
}

/* Sidebar status card */
.vq-sys-card {
    background: rgba(12, 18, 32, 0.85);
    border: 1px solid var(--vq-border);
    border-radius: 12px;
    padding: 12px 14px;
    font-size: 12px;
}

.vq-status-row {
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: var(--vq-emerald);
}

.vq-pulse {
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: var(--vq-emerald);
    box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65);
    animation: vq-pulse-ring 2.2s infinite;
}

@keyframes vq-pulse-ring {
    0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.55); }
    70% { box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }
    100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

.vq-sys-meta {
    margin-top: 9px;
    padding-top: 9px;
    border-top: 1px solid rgba(148, 163, 184, 0.08);
    display: grid;
    grid-template-columns: 1fr auto;
    row-gap: 5px;
    font-size: 11px;
    color: var(--vq-muted);
}

.vq-sys-meta .val {
    font-family: 'JetBrains Mono', monospace;
    color: #CBD5E1;
    font-weight: 500;
}

/* Top page header bar (compact & focused, replaces giant repeating hero) */
.vq-topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 12px;
    padding: 16px 20px;
    margin-bottom: 14px;
    border-radius: var(--vq-radius);
    background: linear-gradient(120deg, rgba(17, 26, 46, 0.92), rgba(10, 15, 28, 0.92));
    border: 1px solid var(--vq-border);
    box-shadow: 0 10px 32px rgba(0, 0, 0, 0.28);
    position: relative;
    overflow: hidden;
}

.vq-topbar::before {
    content: "";
    position: absolute;
    inset: 0 0 auto 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.5), transparent);
}

.vq-topbar-kicker {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.16em;
    color: var(--vq-accent);
    text-transform: uppercase;
}

.vq-topbar-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(22px, 2.5vw, 30px);
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    margin: 3px 0 2px 0;
    line-height: 1.15;
}

.vq-topbar-sub {
    font-size: 13px;
    color: var(--vq-muted);
    max-width: 720px;
}

.vq-badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
}

.vq-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 10px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.06em;
    border: 1px solid var(--vq-border);
    background: rgba(15, 23, 42, 0.72);
    color: #CBD5E1;
    white-space: nowrap;
}

.vq-pill.sim {
    border-color: rgba(245, 158, 11, 0.34);
    background: rgba(245, 158, 11, 0.10);
    color: #FCD34D;
}

.vq-pill.live {
    border-color: rgba(56, 189, 248, 0.34);
    background: rgba(56, 189, 248, 0.10);
    color: #7DD3FC;
}

/* KPI Cards */
.vq-kpi {
    background: linear-gradient(155deg, rgba(17, 26, 46, 0.88), rgba(10, 15, 28, 0.94));
    border: 1px solid var(--vq-border);
    border-radius: var(--vq-radius);
    padding: 16px 18px;
    min-height: 112px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: border-color 0.18s ease, transform 0.18s ease, box-shadow 0.18s ease;
    position: relative;
    overflow: hidden;
    margin-bottom: 10px;
}

.vq-kpi::after {
    content: "";
    position: absolute;
    left: 0;
    top: 14px;
    bottom: 14px;
    width: 2.5px;
    border-radius: 0 3px 3px 0;
    background: var(--vq-accent-bar, var(--vq-accent));
    opacity: 0.75;
}

.vq-kpi:hover {
    border-color: var(--vq-border-hover);
    transform: translateY(-2px);
    box-shadow: 0 12px 26px rgba(0, 0, 0, 0.32);
}

.vq-kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: var(--vq-muted);
    text-transform: uppercase;
}

.vq-kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: clamp(21px, 2vw, 27px);
    font-weight: 700;
    color: #F8FAFC;
    margin-top: 8px;
    line-height: 1.1;
}

.vq-kpi-foot {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-top: 8px;
    font-size: 11px;
    color: var(--vq-dim);
}

.vq-delta {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 10.5px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 999px;
    white-space: nowrap;
}

.vq-delta.pos {
    color: #34D399;
    background: rgba(16, 185, 129, 0.14);
}

.vq-delta.neg {
    color: #FB7185;
    background: rgba(244, 63, 94, 0.14);
}

.vq-delta.neu {
    color: #94A3B8;
    background: rgba(148, 163, 184, 0.12);
}

/* Section headers */
.vq-section {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin: 22px 0 10px 0;
    padding-bottom: 8px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.10);
}

.vq-section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 16px;
    font-weight: 600;
    color: #F1F5F9;
    display: flex;
    align-items: center;
    gap: 8px;
}

.vq-section-idx {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    color: var(--vq-accent);
    background: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.25);
    padding: 2px 7px;
    border-radius: 6px;
}

.vq-section-note {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    color: var(--vq-dim);
}

/* Elevated chart / content card */
.vq-card {
    background: rgba(12, 18, 32, 0.72);
    border: 1px solid var(--vq-border);
    border-radius: var(--vq-radius);
    padding: 16px 18px;
    margin-bottom: 14px;
}

.vq-card-title {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.11em;
    color: var(--vq-muted);
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* Inline info strip */
.vq-strip {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    padding: 9px 14px;
    margin-bottom: 14px;
    border-radius: var(--vq-radius-sm);
    background: rgba(245, 158, 11, 0.06);
    border: 1px solid rgba(245, 158, 11, 0.18);
    font-size: 12px;
    color: #E2C98B;
}

.vq-strip strong {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10.5px;
    letter-spacing: 0.08em;
    color: #FCD34D;
}

/* Streamlit container borders for native chart frames */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--vq-border) !important;
    border-radius: var(--vq-radius) !important;
    background: rgba(12, 18, 32, 0.68) !important;
}

/* Inputs, selectboxes, sliders, buttons */
.stSelectbox > div > div,
.stMultiSelect > div > div,
.stTextInput > div > div > input,
.stNumberInput > div > div > input {
    background-color: #0D1425 !important;
    border-color: rgba(148, 163, 184, 0.18) !important;
    border-radius: 10px !important;
    color: #E6EDF7 !important;
    font-size: 13px !important;
}

.stSelectbox > div > div:focus-within,
.stTextInput > div > div > input:focus {
    border-color: rgba(56, 189, 248, 0.55) !important;
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35) !important;
}

.stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.20), rgba(129, 140, 248, 0.18)) !important;
    border: 1px solid rgba(56, 189, 248, 0.40) !important;
    border-radius: 10px !important;
    color: #F1F5F9 !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    padding: 0.45rem 1rem !important;
    transition: all 0.15s ease !important;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #38BDF8 !important;
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.30), rgba(129, 140, 248, 0.26)) !important;
    transform: translateY(-1px);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: 1px solid var(--vq-border);
    padding-bottom: 4px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 13px;
    font-weight: 500;
    color: var(--vq-muted);
    background: transparent;
}

.stTabs [aria-selected="true"] {
    color: #F8FAFC !important;
    background: rgba(56, 189, 248, 0.12) !important;
    border-bottom-color: transparent !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    background-color: var(--vq-accent) !important;
    height: 2px !important;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid var(--vq-border);
    border-radius: 12px;
    overflow: hidden;
}

/* Native stMetric fallback polish */
div[data-testid="stMetric"] {
    background: rgba(12, 18, 32, 0.82);
    border: 1px solid var(--vq-border);
    border-radius: 12px;
    padding: 13px 15px;
}

/* Signal sandbox prediction card */
.vq-pred-card {
    background: linear-gradient(150deg, rgba(17, 26, 46, 0.92), rgba(10, 15, 28, 0.95));
    border: 1px solid var(--vq-border);
    border-radius: var(--vq-radius);
    padding: 18px 20px;
}

.vq-prob-row {
    display: grid;
    grid-template-columns: 58px 1fr 56px;
    align-items: center;
    gap: 10px;
    margin-top: 9px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
}

.vq-prob-track {
    height: 9px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.10);
    overflow: hidden;
}

.vq-prob-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
}

/* DOM / Order Book table */
.vq-dom-wrap {
    font-family: 'JetBrains Mono', monospace;
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
    background: rgba(8, 12, 22, 0.85);
    border: 1px solid var(--vq-border);
    border-radius: 12px;
    padding: 10px 12px;
}

.vq-dom-hdr, .vq-dom-row {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr 1fr;
    gap: 8px;
    padding: 3.5px 6px;
    align-items: center;
    border-radius: 5px;
    position: relative;
}

.vq-dom-hdr {
    font-size: 9.5px;
    letter-spacing: 0.1em;
    color: var(--vq-dim);
    border-bottom: 1px solid var(--vq-border);
    margin-bottom: 4px;
    padding-bottom: 6px;
}

.vq-dom-spread {
    text-align: center;
    padding: 6px 0;
    margin: 4px 0;
    border-top: 1px dashed rgba(148, 163, 184, 0.18);
    border-bottom: 1px dashed rgba(148, 163, 184, 0.18);
    font-size: 11px;
    color: #CBD5E1;
}

/* Footer */
.vq-footer {
    margin-top: 2.5rem;
    padding: 18px 0 6px 0;
    border-top: 1px solid var(--vq-border);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.1em;
    color: var(--vq-dim);
}

/* Custom scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: #06090F; }
::-webkit-scrollbar-thumb { background: #1E293B; border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: #334155; }
</style>
        """,
        unsafe_allow_html=True,
    )


def render_topbar(kicker: str, title: str, subtitle: str, badges: list[tuple[str, str]] | None = None) -> None:
    """Render a compact, consistent page header bar."""
    badge_html = ""
    if badges:
        pills = []
        for label, variant in badges:
            cls = f"vq-pill {variant}".strip()
            pills.append(f'<span class="{cls}">{label}</span>')
        badge_html = f'<div class="vq-badge-row">{"".join(pills)}</div>'

    st.markdown(
        f"""
        <div class="vq-topbar">
            <div>
                <div class="vq-topbar-kicker">{kicker}</div>
                <div class="vq-topbar-title">{title}</div>
                <div class="vq-topbar-sub">{subtitle}</div>
            </div>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer_strip() -> None:
    """Compact synthetic-environment notice (replaces harsh yellow st.warning)."""
    st.markdown(
        """
        <div class="vq-strip">
            <strong>SIMULATED DATA</strong>
            <span>All limit order book snapshots, ML evaluations, and backtest results are generated from synthetic research data — no live exchange feed or real trading performance is represented.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(idx: str, title: str, note: str = "") -> None:
    """Render a numbered section divider with optional right-aligned note."""
    note_html = f'<div class="vq-section-note">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="vq-section">
            <div class="vq-section-title">
                <span class="vq-section-idx">{idx}</span>
                <span>{title}</span>
            </div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi(
    label: str,
    value: str,
    note: str = "",
    delta: str | None = None,
    delta_kind: str = "neu",
    accent: str | None = None,
) -> None:
    """Render an institutional KPI card with monospace tabular numbers."""
    bar_style = f' style="--vq-accent-bar: {accent};"' if accent else ""
    delta_html = (
        f'<span class="vq-delta {delta_kind}">{delta}</span>' if delta else ""
    )
    st.markdown(
        f"""
        <div class="vq-kpi"{bar_style}>
            <div class="vq-kpi-label">{label}</div>
            <div class="vq-kpi-value">{value}</div>
            <div class="vq-kpi-foot">
                <span>{note}</span>
                {delta_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_fig(
    fig: go.Figure,
    title: str = "",
    height: int = 340,
    x_title: str = "",
    y_title: str = "",
    show_legend: bool = False,
    margin: dict | None = None,
) -> go.Figure:
    """Apply consistent dark quant-terminal styling to a Plotly figure."""
    fig.update_layout(
        title=dict(
            text=title,
            x=0.01,
            xanchor="left",
            y=0.96,
            font=dict(family="Space Grotesk, sans-serif", size=14.5, color="#E6EDF7"),
        ) if title else None,
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(6, 9, 15, 0.35)",
        font=dict(family="Inter, sans-serif", size=12, color="#94A3B8"),
        margin=margin or dict(l=14, r=14, t=46 if title else 18, b=14),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#CBD5E1"),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="rgba(56, 189, 248, 0.45)",
            font=dict(family="JetBrains Mono, monospace", size=11.5, color="#F8FAFC"),
        ),
        xaxis=dict(
            title=dict(text=x_title, font=dict(size=11, color="#64748B")) if x_title else None,
            showgrid=False,
            zeroline=False,
            showline=True,
            linecolor="rgba(148, 163, 184, 0.14)",
            tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#64748B"),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(size=11, color="#64748B")) if y_title else None,
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.08)",
            zeroline=False,
            showline=False,
            tickfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#64748B"),
        ),
    )
    return fig

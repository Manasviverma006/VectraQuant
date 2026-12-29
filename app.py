"""VectraQuant — Quantitative Finance & Market Microstructure Terminal."""

from __future__ import annotations

import streamlit as st

from ui.data_loader import load_engineered_data
from ui.theme import inject_css
from ui.views import (
    render_backtest_lab,
    render_command_center,
    render_data_observatory,
    render_market_intelligence,
    render_model_lab,
)

st.set_page_config(
    page_title="VectraQuant | Intelligence Terminal",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()

try:
    df = load_engineered_data()
except Exception as exc:
    st.error(f"Unable to load VectraQuant dataset: {exc}")
    st.stop()

required = ["symbol", "mid_price", "spread", "order_imbalance_10"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error(f"Missing required columns in dataset: {missing}")
    st.stop()

# ---------------------------------------------------------------------------
# Sidebar Navigation & Global Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="vq-brand">
            <div class="vq-brand-mark">VQ</div>
            <div>
                <div class="vq-brand-name">VECTRA<span>QUANT</span></div>
                <div class="vq-brand-sub">QUANT INTELLIGENCE TERMINAL</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown('<div class="vq-nav-label">Workspace</div>', unsafe_allow_html=True)

    page = st.radio(
        "Workspace",
        [
            "Command Center",
            "Market Intelligence",
            "Model Lab",
            "Backtest Lab",
            "Data Observatory",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown('<div class="vq-nav-label">Session Scope</div>', unsafe_allow_html=True)
    session_options = ["All Sessions"] + (
        sorted(df["trading_date"].dropna().unique().tolist())
        if "trading_date" in df.columns
        else []
    )
    selected_date = st.selectbox(
        "Trading Date",
        session_options,
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        f"""
        <div class="vq-sys-card">
            <div class="vq-status-row">
                <span class="vq-pulse"></span>
                <span>TERMINAL ONLINE</span>
            </div>
            <div class="vq-sys-meta">
                <span>Feed Mode</span><span class="val">SYNTHETIC</span>
                <span>Venue</span><span class="val">VQEX</span>
                <span>Records</span><span class="val">{len(df):,}</span>
                <span>Assets</span><span class="val">{df['symbol'].nunique()}</span>
                <span>Build</span><span class="val">v2.0</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Route to Active View
# ---------------------------------------------------------------------------
if page == "Command Center":
    render_command_center(df, selected_date)
elif page == "Market Intelligence":
    render_market_intelligence(df, selected_date)
elif page == "Model Lab":
    render_model_lab(df)
elif page == "Backtest Lab":
    render_backtest_lab()
elif page == "Data Observatory":
    render_data_observatory(df)

# ---------------------------------------------------------------------------
# Minimal Terminal Footer
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="vq-footer">
        <span>VECTRAQUANT // QUANTITATIVE MICROSTRUCTURE RESEARCH</span>
        <span>SYNTHETIC DATASET • NO LIVE EXECUTION</span>
    </div>
    """,
    unsafe_allow_html=True,
)

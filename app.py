
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime

# ==========================================================
# CONFIG
# ==========================================================

st.set_page_config(
    page_title="VECTRAQUANT | Intelligence Terminal",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "vectraquant_engineered.csv"

# ==========================================================
# DATA
# ==========================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)

try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()

required = ["symbol", "mid_price", "spread", "order_imbalance_10"]
missing = [c for c in required if c not in df.columns]

if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()

# ==========================================================
# DESIGN SYSTEM
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg: #070914;
    --panel: #101426;
    --panel2: #151b31;
    --line: #242d49;
    --cyan: #00e5ff;
    --blue: #4776ff;
    --purple: #a855f7;
    --text: #f3f6ff;
    --muted: #818ba8;
}

.stApp {
    background:
      radial-gradient(ellipse at 15% 0%, rgba(71,118,255,.12), transparent 35%),
      radial-gradient(ellipse at 90% 15%, rgba(168,85,247,.10), transparent 30%),
      var(--bg);
    color: var(--text);
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1600px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#0c1021,#090d19);
    border-right: 1px solid #242d49;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

h1,h2,h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text) !important;
}

.brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 29px;
    font-weight: 800;
    letter-spacing: -1.8px;
    color: white;
}

.brand span {
    color: var(--cyan);
    text-shadow: 0 0 18px rgba(0,229,255,.65);
}

.brand-sub {
    color: #697795;
    font-size: 9px;
    letter-spacing: 3px;
    margin-top: 5px;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 30px;
    border: 1px solid #293958;
    border-radius: 18px;
    background: linear-gradient(115deg,
      rgba(21,32,63,.97),
      rgba(17,19,42,.96) 60%,
      rgba(39,21,65,.85));
    box-shadow: 0 15px 50px rgba(0,0,0,.25);
    margin-bottom: 22px;
}

.hero:after {
    content: "";
    position: absolute;
    width: 280px;
    height: 280px;
    right: -90px;
    top: -130px;
    border-radius: 50%;
    background: rgba(0,229,255,.10);
    filter: blur(50px);
}

.hero-kicker {
    color: var(--cyan);
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 3px;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(27px, 4vw, 42px);
    font-weight: 700;
    letter-spacing: -1.7px;
    color: white;
    margin-top: 10px;
}

.hero-title span {
    background: linear-gradient(90deg,#00e5ff,#8b80ff,#c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-description {
    color: #9caaca;
    font-size: 13px;
    margin-top: 10px;
}

.terminal-tag {
    display: inline-block;
    border: 1px solid rgba(0,229,255,.3);
    background: rgba(0,229,255,.07);
    color: #61eaff;
    padding: 7px 12px;
    border-radius: 30px;
    font-size: 10px;
    letter-spacing: 1px;
    font-weight: 700;
    margin-top: 18px;
}

.metric {
    background: linear-gradient(145deg,#151c32,#101526);
    border: 1px solid #273450;
    border-radius: 15px;
    padding: 19px;
    min-height: 128px;
    box-shadow: 0 8px 25px rgba(0,0,0,.15);
    transition: all .2s ease;
}

.metric:hover {
    border-color: #00bfe8;
    box-shadow: 0 0 22px rgba(0,229,255,.10);
    transform: translateY(-3px);
}

.metric-top {
    color: #8b98b5;
    font-size: 10px;
    letter-spacing: 1.5px;
    font-weight: 700;
}

.metric-number {
    font-family: 'Space Grotesk', sans-serif;
    color: white;
    font-size: 28px;
    font-weight: 700;
    margin-top: 15px;
}

.metric-foot {
    color: #687895;
    font-size: 10px;
    margin-top: 5px;
}

.section {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 17px;
    font-weight: 700;
    color: white;
    margin: 26px 0 13px 0;
    letter-spacing: -.3px;
}

.section span {
    color: var(--cyan);
}

.panel {
    background: linear-gradient(145deg,#11182c,#0d1222);
    border: 1px solid #26334f;
    border-radius: 15px;
    padding: 18px;
}

.panel-label {
    font-size: 10px;
    color: #7e8ba9;
    letter-spacing: 1.6px;
    font-weight: 700;
}

.panel-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 25px;
    color: white;
    font-weight: 700;
    margin-top: 9px;
}

.status {
    color: #5ef0b1;
    font-size: 10px;
    letter-spacing: 1px;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background: #11182c;
    border: 1px solid #26334f;
    border-radius: 13px;
    padding: 14px;
}

div[data-testid="stMetricLabel"] {
    color: #9caaca;
}

div[data-testid="stMetricValue"] {
    color: white;
}

.stSelectbox > div > div {
    background: #121a30;
    border-color: #344361;
    border-radius: 9px;
}

.stRadio label {
    color: #c6d1e8 !important;
}

.stButton button {
    background: linear-gradient(100deg,#126bba,#5540a9);
    color: white;
    border: 1px solid #5379dc;
    border-radius: 9px;
    font-weight: 600;
}

.stButton button:hover {
    border-color: var(--cyan);
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid #26334f;
    border-radius: 12px;
}

hr {
    border-color: #27324c;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.markdown(
        '<div class="brand">VECTRA<span>QUANT</span></div>'
        '<div class="brand-sub">QUANT INTELLIGENCE SYSTEM</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("##### ◈ NAVIGATION")

    page = st.radio(
        "Navigation",
        [
            "Command Center",
            "Market Intelligence",
            "Data Observatory"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("##### SYSTEM STATUS")

    st.markdown(
        '<div class="status">● APPLICATION ONLINE</div>',
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown(
        '<div class="panel-label">DATA ENVIRONMENT</div>'
        '<div style="color:#dce7ff;font-size:13px;margin-top:7px;">'
        'Synthetic Research Dataset</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.caption("VQ TERMINAL // BUILD 01.0")
    st.caption("Quantitative Research Environment")

# ==========================================================
# HERO
# ==========================================================

st.markdown("""
<div class="hero">
    <div class="hero-kicker">VQ // QUANTITATIVE INTELLIGENCE</div>
    <div class="hero-title">
        THINK BEYOND THE <span>MARKET.</span>
    </div>
    <div class="hero-description">
        A machine-learning powered research environment for
        market microstructure, predictive modelling and quantitative strategy analysis.
    </div>
    <div class="terminal-tag">◈ EXPERIMENTAL RESEARCH TERMINAL</div>
</div>
""", unsafe_allow_html=True)

st.warning(
    "SIMULATED ENVIRONMENT — All market observations are synthetic. "
    "No live exchange feed or verified trading performance is represented."
)

# ==========================================================
# HELPERS
# ==========================================================

def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric">
        <div class="metric-top">{label}</div>
        <div class="metric-number">{value}</div>
        <div class="metric-foot">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def chart_layout(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#aab8d2", family="Inter"),
        margin=dict(l=15,r=15,t=50,b=15),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            color="#7888a8"
        ),
        yaxis=dict(
            gridcolor="rgba(115,140,190,.12)",
            zeroline=False,
            color="#7888a8"
        ),
        title_font=dict(size=15, color="white")
    )
    return fig

# ==========================================================
# COMMAND CENTER
# ==========================================================

if page == "Command Center":

    st.markdown(
        '<div class="section"><span>01 /</span> SYSTEM OVERVIEW</div>',
        unsafe_allow_html=True
    )

    total = len(df)
    instruments = df["symbol"].nunique()
    avg_price = df["mid_price"].mean()
    avg_spread = df["spread"].mean()

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        metric_card("TOTAL OBSERVATIONS",f"{total:,}","Research records")

    with c2:
        metric_card("INSTRUMENTS",str(instruments),"Unique simulated assets")

    with c3:
        metric_card("AVERAGE MID PRICE",f"{avg_price:.3f}","Across all observations")

    with c4:
        metric_card("AVERAGE SPREAD",f"{avg_spread:.5f}","Market spread")

    # Market watch

    st.markdown(
        '<div class="section"><span>02 /</span> MARKET WATCH</div>',
        unsafe_allow_html=True
    )

    summary = df.groupby("symbol").agg(
        Observations=("mid_price","count"),
        Mid_Price=("mid_price","mean"),
        Spread=("spread","mean"),
        Imbalance=("order_imbalance_10","mean")
    ).reset_index()

    summary.columns = [
        "Instrument","Observations","Mid Price","Spread","Order Imbalance"
    ]

    st.dataframe(
        summary.round(5),
        use_container_width=True,
        hide_index=True
    )

    # Price and imbalance

    st.markdown(
        '<div class="section"><span>03 /</span> MARKET SIGNALS</div>',
        unsafe_allow_html=True
    )

    left,right = st.columns([1.65,1])

    with left:

        symbol = st.selectbox(
            "SELECT INSTRUMENT",
            sorted(df["symbol"].dropna().unique())
        )

        selected = df[df["symbol"] == symbol].copy()

        if "timestamp" in selected.columns:
            selected = selected.sort_values("timestamp")
            x = selected["timestamp"]
        else:
            x = list(range(len(selected)))

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=x,
            y=selected["mid_price"],
            mode="lines",
            name="Mid Price",
            line=dict(color="#00d9ff",width=2.3),
            fill="tozeroy",
            fillcolor="rgba(0,217,255,.06)"
        ))

        fig.update_layout(
            title=f"{symbol} // PRICE MOVEMENT",
            hovermode="x unified"
        )

        st.plotly_chart(
            chart_layout(fig,390),
            use_container_width=True
        )

    with right:

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=summary["Instrument"],
            y=summary["Order Imbalance"],
            marker=dict(
                color=summary["Order Imbalance"],
                colorscale=[[0,"#a855f7"],[0.5,"#27334f"],[1,"#00d9ff"]],
                line=dict(width=0)
            )
        ))

        fig.update_layout(
            title="ORDER IMBALANCE",
            showlegend=False
        )

        st.plotly_chart(
            chart_layout(fig,390),
            use_container_width=True
        )

    # Direction distribution

    if "target_direction_5" in df.columns:

        st.markdown(
            '<div class="section"><span>04 /</span> DIRECTIONAL LANDSCAPE</div>',
            unsafe_allow_html=True
        )

        counts = df["target_direction_5"].dropna().value_counts()

        fig = go.Figure(go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=.72,
            marker=dict(
                colors=["#00d9ff","#a855f7","#64748b"],
                line=dict(color="#0b1020",width=4)
            ),
            textinfo="label+percent",
            textfont=dict(color="white")
        ))

        fig.update_layout(
            title="FIVE-OBSERVATION FUTURE DIRECTION",
            showlegend=False,
            annotations=[dict(
                text="DIRECTION",
                x=.5,y=.5,
                font=dict(size=13,color="white"),
                showarrow=False
            )]
        )

        st.plotly_chart(
            chart_layout(fig,350),
            use_container_width=True
        )

# ==========================================================
# MARKET INTELLIGENCE
# ==========================================================

elif page == "Market Intelligence":

    st.markdown("## ◈ MARKET INTELLIGENCE")
    st.caption("Explore instrument behaviour and market microstructure.")

    symbol = st.selectbox(
        "Select Instrument",
        sorted(df["symbol"].dropna().unique())
    )

    data = df[df["symbol"] == symbol].copy()

    a,b,c = st.columns(3)

    a.metric("AVERAGE PRICE",f"{data['mid_price'].mean():.4f}")
    b.metric("AVERAGE SPREAD",f"{data['spread'].mean():.5f}")
    c.metric("ORDER IMBALANCE",f"{data['order_imbalance_10'].mean():.4f}")

    fig = go.Figure()

    if "timestamp" in data.columns:
        data = data.sort_values("timestamp")
        x = data["timestamp"]
    else:
        x = list(range(len(data)))

    fig.add_trace(go.Scatter(
        x=x,
        y=data["mid_price"],
        name="Mid Price",
        line=dict(color="#00d9ff",width=2)
    ))

    fig.update_layout(title="PRICE SERIES")
    st.plotly_chart(chart_layout(fig,400),use_container_width=True)

    depth_options = [
        ("bid_depth_10","ask_depth_10"),
        ("bid_depth","ask_depth")
    ]

    depth_pair = next(
        ((b,a) for b,a in depth_options if b in data.columns and a in data.columns),
        None
    )

    if depth_pair:

        bid_col,ask_col = depth_pair

        depth = pd.DataFrame({
            "Side":["Bid Depth","Ask Depth"],
            "Quantity":[data[bid_col].mean(),data[ask_col].mean()]
        })

        fig = go.Figure(go.Bar(
            x=depth["Side"],
            y=depth["Quantity"],
            marker_color=["#00d9ff","#a855f7"]
        ))

        fig.update_layout(title="AVERAGE ORDER BOOK DEPTH")

        st.plotly_chart(chart_layout(fig,320),use_container_width=True)

    st.markdown("### Observation Records")
    st.dataframe(data.tail(30),use_container_width=True,hide_index=True)

# ==========================================================
# DATA OBSERVATORY
# ==========================================================

elif page == "Data Observatory":

    st.markdown("## ◈ DATA OBSERVATORY")
    st.caption("Inspect the underlying VectraQuant research dataset.")

    a,b,c = st.columns(3)

    a.metric("ROWS",f"{df.shape[0]:,}")
    b.metric("FEATURES",f"{df.shape[1]:,}")
    c.metric("MISSING VALUES",f"{df.isnull().sum().sum():,}")

    st.markdown("### FEATURE REGISTRY")

    info = pd.DataFrame({
        "Feature":df.columns,
        "Data Type":df.dtypes.astype(str).values,
        "Missing Values":df.isnull().sum().values
    })

    st.dataframe(info,use_container_width=True,hide_index=True)

    st.markdown("### DATA PREVIEW")

    st.dataframe(
        df.head(100),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "↓ EXPORT RESEARCH DATA",
        df.to_csv(index=False).encode("utf-8"),
        file_name="vectraquant_data.csv",
        mime="text/csv"
    )

# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;padding:15px;color:#63718f;">
    <div style="font-family:Space Grotesk;font-size:16px;
    font-weight:700;letter-spacing:3px;color:#b5c8ed;">
    V E C T R A Q U A N T
    </div>
    <div style="font-size:9px;letter-spacing:2px;margin-top:7px;">
    QUANTITATIVE RESEARCH • MACHINE INTELLIGENCE • MARKET MICROSTRUCTURE
    </div>
    <div style="font-size:9px;margin-top:12px;">
    EXPERIMENTAL BUILD // SYNTHETIC DATA ENVIRONMENT
    </div>
</div>
""", unsafe_allow_html=True)

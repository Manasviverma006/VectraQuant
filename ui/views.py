"""Page view renderers for the VectraQuant Intelligence Terminal."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ui.data_loader import (
    CLASS_LABELS,
    evaluate_models,
    load_backtest_trades,
    load_data_dictionary,
    load_ml_artifacts,
)
from ui.theme import (
    INSTRUMENT_COLORS,
    PALETTE,
    PLOTLY_CONFIG,
    render_disclaimer_strip,
    render_kpi,
    render_section,
    render_topbar,
    style_plotly_fig,
)


def _format_price_axis(series: pd.Series, pad_ratio: float = 0.14) -> list[float]:
    ymin = float(series.min())
    ymax = float(series.max())
    span = max(ymax - ymin, ymax * 0.002, 0.01)
    return [ymin - span * pad_ratio, ymax + span * pad_ratio]


def _render_dom_ladder(row: pd.Series, levels: int = 10) -> None:
    """Render an institutional 10-level Depth-of-Market (DOM) order book ladder."""
    asks = []
    bids = []
    for i in range(levels, 0, -1):
        p_col, q_col = f"ask_price_{i}", f"ask_qty_{i}"
        if p_col in row and q_col in row:
            asks.append((i, float(row[p_col]), int(row[q_col])))
    for i in range(1, levels + 1):
        p_col, q_col = f"bid_price_{i}", f"bid_qty_{i}"
        if p_col in row and q_col in row:
            bids.append((i, float(row[p_col]), int(row[q_col])))

    if not asks or not bids:
        st.info("Full 10-level order book columns are not available for this dataset.")
        return

    ask_cum = {}
    running = 0
    for lvl, _, qty in reversed(asks):
        running += qty
        ask_cum[lvl] = running
    bid_cum = {}
    running = 0
    for lvl, _, qty in bids:
        running += qty
        bid_cum[lvl] = running

    max_qty = max([q for _, _, q in asks + bids] + [1])

    rows_html = [
        '<div class="vq-dom-wrap">',
        '<div class="vq-dom-hdr"><span>LVL</span><span style="text-align:right">PRICE</span><span style="text-align:right">SIZE</span><span style="text-align:right">CUM QTY</span></div>',
    ]

    for lvl, price, qty in asks:
        pct = min(100.0, (qty / max_qty) * 100.0)
        bg = f"linear-gradient(270deg, rgba(244,63,94,0.22) {pct:.1f}%, transparent {pct:.1f}%)"
        rows_html.append(
            f'<div class="vq-dom-row" style="background:{bg};">'
            f'<span style="color:#64748B;">A{lvl}</span>'
            f'<span style="text-align:right;color:#FB7185;font-weight:600;">{price:.2f}</span>'
            f'<span style="text-align:right;color:#E2E8F0;">{qty:,}</span>'
            f'<span style="text-align:right;color:#94A3B8;">{ask_cum[lvl]:,}</span>'
            f"</div>"
        )

    spread = float(row.get("spread", asks[-1][1] - bids[0][1]))
    mid = float(row.get("mid_price", (asks[-1][1] + bids[0][1]) / 2))
    bps = (spread / mid * 10_000) if mid > 0 else 0.0
    rows_html.append(
        f'<div class="vq-dom-spread">'
        f'MID <span style="color:#38BDF8;font-weight:700;">{mid:.3f}</span> &nbsp;|&nbsp; '
        f'SPREAD <span style="color:#FCD34D;font-weight:600;">{spread:.3f}</span> ({bps:.2f} bps)'
        f"</div>"
    )

    for lvl, price, qty in bids:
        pct = min(100.0, (qty / max_qty) * 100.0)
        bg = f"linear-gradient(270deg, rgba(16,185,129,0.22) {pct:.1f}%, transparent {pct:.1f}%)"
        rows_html.append(
            f'<div class="vq-dom-row" style="background:{bg};">'
            f'<span style="color:#64748B;">B{lvl}</span>'
            f'<span style="text-align:right;color:#34D399;font-weight:600;">{price:.2f}</span>'
            f'<span style="text-align:right;color:#E2E8F0;">{qty:,}</span>'
            f'<span style="text-align:right;color:#94A3B8;">{bid_cum[lvl]:,}</span>'
            f"</div>"
        )

    rows_html.append("</div>")
    st.markdown("".join(rows_html), unsafe_allow_html=True)


# ============================================================================
# PAGE 1 — COMMAND CENTER
# ============================================================================


def render_command_center(df: pd.DataFrame, selected_date: str) -> None:
    dates = sorted(df["trading_date"].dropna().unique()) if "trading_date" in df.columns else []
    scope_df = df if selected_date == "All Sessions" else df[df["trading_date"] == selected_date]

    render_topbar(
        kicker="VQ // COMMAND CENTER",
        title="Market Microstructure Terminal",
        subtitle="Cross-asset limit order book monitoring, imbalance signals, and out-of-sample ML intelligence.",
        badges=[
            ("SIMULATED ENVIRONMENT", "sim"),
            (f"{df['symbol'].nunique()} INSTRUMENTS", "live"),
            (f"{len(scope_df):,} OBS IN VIEW", ""),
        ],
    )
    render_disclaimer_strip()

    eval_res = evaluate_models()
    total_obs = len(scope_df)
    instruments = scope_df["symbol"].nunique()
    avg_spread_bps = float(scope_df["spread_bps"].mean()) if "spread_bps" in scope_df.columns else 0.0
    avg_spread = float(scope_df["spread"].mean())
    avg_imb = float(scope_df["order_imbalance_10"].mean())
    imb_kind = "pos" if avg_imb >= 0 else "neg"
    imb_tag = "BID SKEW" if avg_imb >= 0 else "ASK SKEW"

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi(
            "OBSERVATIONS",
            f"{total_obs:,}",
            selected_date,
            accent=PALETTE["accent"],
        )
    with k2:
        render_kpi(
            "INSTRUMENTS",
            str(instruments),
            "Ticks: 0.01 / 0.05",
            accent=PALETTE["indigo"],
        )
    with k3:
        render_kpi(
            "MEAN SPREAD",
            f"{avg_spread_bps:.2f} bps",
            f"Raw avg: {avg_spread:.4f}",
            accent=PALETTE["amber"],
        )
    with k4:
        render_kpi(
            "ORDER IMBALANCE",
            f"{avg_imb:+.4f}",
            "10-level LOB avg",
            delta=imb_tag,
            delta_kind=imb_kind,
            accent=PALETTE["emerald"] if avg_imb >= 0 else PALETTE["rose"],
        )
    with k5:
        if eval_res:
            rf_acc = eval_res["models"]["Random Forest"]["accuracy"]
            edge_pp = (rf_acc - eval_res["baseline_acc"]) * 100
            render_kpi(
                "RF TEST ACCURACY",
                f"{rf_acc * 100:.1f}%",
                f"n = {eval_res['n_test']:,} OOS",
                delta=f"{edge_pp:+.1f} pp vs base",
                delta_kind="pos" if edge_pp >= 0 else "neg",
                accent=PALETTE["emerald"],
            )
        else:
            render_kpi("RF TEST ACCURACY", "N/A", "Model artifacts missing")

    # 01 / Market Watch with sparklines & directional skew
    render_section("01", "Market Watch", "Cross-instrument snapshot • sparklines show latest session")

    spark_date = dates[-1] if selected_date == "All Sessions" and dates else selected_date
    watch_rows = []
    for sym in sorted(scope_df["symbol"].dropna().unique()):
        sdf = scope_df[scope_df["symbol"] == sym].sort_values("timestamp")
        sp_df = df[(df["symbol"] == sym) & (df["trading_date"] == spark_date)].sort_values("timestamp") if dates else sdf
        last_price = float(sp_df["mid_price"].iloc[-1]) if len(sp_df) else float(sdf["mid_price"].iloc[-1])
        first_price = float(sp_df["mid_price"].iloc[0]) if len(sp_df) else float(sdf["mid_price"].iloc[0])
        sess_ret_pct = ((last_price - first_price) / first_price * 100) if first_price else 0.0
        up_share = float((sdf["target_direction_5"] == "UP").mean() * 100) if "target_direction_5" in sdf.columns else 0.0
        # Downsample sparkline cleanly to 40 points
        spark_vals = sp_df["mid_price"].iloc[:: max(1, len(sp_df) // 40)].round(3).tolist()
        watch_rows.append(
            {
                "Instrument": sym,
                "Company": str(sdf["company_name"].iloc[0]) if "company_name" in sdf.columns else sym,
                "Tick": float(sdf["tick_size"].iloc[0]) if "tick_size" in sdf.columns else 0.01,
                "Last Price": last_price,
                "Session Δ %": sess_ret_pct,
                "Trend": spark_vals,
                "Spread (bps)": float(sdf["spread_bps"].mean()) if "spread_bps" in sdf.columns else 0.0,
                "Imbalance": float(sdf["order_imbalance_10"].mean()),
                "UP Share %": up_share,
                "Obs": int(len(sdf)),
            }
        )

    watch_df = pd.DataFrame(watch_rows)
    st.dataframe(
        watch_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Instrument": st.column_config.TextColumn("Instrument", width="small"),
            "Company": st.column_config.TextColumn("Company", width="medium"),
            "Tick": st.column_config.NumberColumn("Tick", format="%.2f", width="small"),
            "Last Price": st.column_config.NumberColumn("Last Mid", format="%.3f"),
            "Session Δ %": st.column_config.NumberColumn("Session Δ", format="%+.2f%%"),
            "Trend": st.column_config.LineChartColumn(
                f"Intraday ({spark_date})",
                width="medium",
            ),
            "Spread (bps)": st.column_config.NumberColumn("Spread", format="%.2f bps"),
            "Imbalance": st.column_config.ProgressColumn(
                "OBI-10",
                format="%+.4f",
                min_value=-0.30,
                max_value=0.30,
            ),
            "UP Share %": st.column_config.NumberColumn("UP %", format="%.1f%%"),
            "Obs": st.column_config.NumberColumn("Obs", format="%d"),
        },
    )

    # 02 / Price Action & Order Imbalance
    render_section("02", "Price Action & Imbalance Signals", "Session-scoped to prevent cross-day discontinuities")

    left, right = st.columns([1.6, 1.0])
    with left:
        with st.container(border=True):
            ctrl1, ctrl2, ctrl3 = st.columns([1.3, 1.1, 0.9])
            with ctrl1:
                chart_sym = st.selectbox(
                    "Instrument",
                    sorted(df["symbol"].dropna().unique()),
                    key="cc_sym",
                    label_visibility="collapsed",
                )
            with ctrl2:
                default_idx = len(dates) - 1 if dates else 0
                if selected_date != "All Sessions" and selected_date in dates:
                    default_idx = dates.index(selected_date)
                chart_date = st.selectbox(
                    "Session",
                    dates,
                    index=default_idx,
                    key="cc_date",
                    label_visibility="collapsed",
                )
            with ctrl3:
                show_micro = st.toggle("Microprice", value=True, key="cc_micro")

            c_df = df[(df["symbol"] == chart_sym) & (df["trading_date"] == chart_date)].sort_values("timestamp")
            x_vals = c_df["time_label"] if "time_label" in c_df.columns else c_df["observation_index"]
            accent = INSTRUMENT_COLORS.get(chart_sym, PALETTE["accent"])

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=c_df["mid_price"],
                    mode="lines",
                    name="Mid Price",
                    line=dict(color=accent, width=2.2),
                    hovertemplate="<b>%{x}</b><br>Mid: %{y:.4f}<extra></extra>",
                )
            )
            if show_micro and "microprice" in c_df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=c_df["microprice"],
                        mode="lines",
                        name="Microprice",
                        line=dict(color=PALETTE["amber"], width=1.4, dash="dot"),
                        opacity=0.88,
                        hovertemplate="Micro: %{y:.4f}<extra></extra>",
                    )
                )

            style_plotly_fig(
                fig,
                title=f"{chart_sym}  ·  {chart_date}",
                height=345,
                show_legend=show_micro,
            )
            fig.update_layout(hovermode="x unified")
            fig.update_yaxes(range=_format_price_axis(c_df["mid_price"]))
            fig.update_xaxes(nticks=8)
            st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with right:
        with st.container(border=True):
            imb_df = watch_df.sort_values("Imbalance", ascending=True)
            bar_colors = [PALETTE["emerald"] if v >= 0 else PALETTE["rose"] for v in imb_df["Imbalance"]]
            fig_imb = go.Figure(
                go.Bar(
                    x=imb_df["Imbalance"],
                    y=imb_df["Instrument"],
                    orientation="h",
                    marker=dict(color=bar_colors, line=dict(width=0)),
                    text=[f"{v:+.4f}" for v in imb_df["Imbalance"]],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono, monospace", size=11, color="#CBD5E1"),
                    hovertemplate="<b>%{y}</b><br>Avg OBI-10: %{x:+.5f}<extra></extra>",
                )
            )
            max_abs = max(float(imb_df["Imbalance"].abs().max()), 0.02)
            fig_imb.add_vline(x=0, line_width=1, line_color="rgba(148,163,184,0.35)")
            style_plotly_fig(
                fig_imb,
                title="Mean Order Imbalance (OBI-10)",
                height=392,
            )
            fig_imb.update_xaxes(range=[-max_abs * 1.45, max_abs * 1.45], showgrid=True, gridcolor=PALETTE["grid"])
            fig_imb.update_yaxes(showgrid=False)
            st.plotly_chart(fig_imb, width="stretch", theme=None, config=PLOTLY_CONFIG)

    # 03 / Directional Landscape
    if "target_direction_5" in scope_df.columns:
        render_section("03", "Directional Landscape", "5-observation forward mid-price return classification")
        d1, d2 = st.columns([1.0, 1.5])
        with d1:
            with st.container(border=True):
                counts = scope_df["target_direction_5"].dropna().value_counts()
                ordered_labels = [lbl for lbl in ["UP", "FLAT", "DOWN"] if lbl in counts.index]
                ordered_vals = [int(counts[lbl]) for lbl in ordered_labels]
                cmap = {"UP": PALETTE["emerald"], "FLAT": PALETTE["amber"], "DOWN": PALETTE["rose"]}
                fig_pie = go.Figure(
                    go.Pie(
                        labels=ordered_labels,
                        values=ordered_vals,
                        hole=0.68,
                        sort=False,
                        marker=dict(
                            colors=[cmap[lbl] for lbl in ordered_labels],
                            line=dict(color="#0C1220", width=3),
                        ),
                        textinfo="label+percent",
                        textfont=dict(family="JetBrains Mono, monospace", size=11, color="#F8FAFC"),
                        hovertemplate="<b>%{label}</b><br>%{value:,} obs (%{percent})<extra></extra>",
                    )
                )
                style_plotly_fig(fig_pie, title="Aggregate Class Balance", height=310)
                fig_pie.add_annotation(
                    text=f"<b>{sum(ordered_vals):,}</b><br><span style='font-size:10px;color:#64748B;'>LABELED</span>",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(family="JetBrains Mono, monospace", size=15, color="#F1F5F9"),
                )
                st.plotly_chart(fig_pie, width="stretch", theme=None, config=PLOTLY_CONFIG)

        with d2:
            with st.container(border=True):
                ct = (
                    pd.crosstab(
                        scope_df["symbol"],
                        scope_df["target_direction_5"],
                        normalize="index",
                    )
                    * 100
                )
                fig_stack = go.Figure()
                for lbl, col in [
                    ("UP", PALETTE["emerald"]),
                    ("FLAT", PALETTE["amber"]),
                    ("DOWN", PALETTE["rose"]),
                ]:
                    if lbl in ct.columns:
                        fig_stack.add_trace(
                            go.Bar(
                                name=lbl,
                                y=ct.index,
                                x=ct[lbl],
                                orientation="h",
                                marker_color=col,
                                text=[f"{v:.1f}%" for v in ct[lbl]],
                                textposition="inside",
                                textfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#06090F"),
                                hovertemplate=f"<b>%{{y}}</b> · {lbl}: %{{x:.1f}}%<extra></extra>",
                            )
                        )
                style_plotly_fig(
                    fig_stack,
                    title="Directional Share by Instrument",
                    height=310,
                    show_legend=True,
                )
                fig_stack.update_layout(barmode="stack")
                fig_stack.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=False)
                fig_stack.update_yaxes(showgrid=False)
                st.plotly_chart(fig_stack, width="stretch", theme=None, config=PLOTLY_CONFIG)


# ============================================================================
# PAGE 2 — MARKET INTELLIGENCE (10-LEVEL LOB + MICROSTRUCTURE)
# ============================================================================


def render_market_intelligence(df: pd.DataFrame, selected_date: str) -> None:
    symbols = sorted(df["symbol"].dropna().unique())
    dates = sorted(df["trading_date"].dropna().unique())

    render_topbar(
        kicker="VQ // MARKET INTELLIGENCE",
        title="Limit Order Book & Microstructure",
        subtitle="Inspect 10-level depth ladders, cumulative liquidity, microprice skew, and feature correlations.",
        badges=[
            ("10-LEVEL LOB", "live"),
            ("5s SNAPSHOT INTERVAL", ""),
        ],
    )

    f1, f2, f3 = st.columns([1.2, 1.1, 2.0])
    with f1:
        symbol = st.selectbox("Instrument", symbols, key="mi_sym")
    with f2:
        default_d = dates.index(selected_date) if selected_date in dates else len(dates) - 1
        session_date = st.selectbox("Trading Session", dates, index=default_d, key="mi_date")
    sess_df = df[(df["symbol"] == symbol) & (df["trading_date"] == session_date)].sort_values("observation_index").reset_index(drop=True)
    with f3:
        snap_idx = st.slider(
            "LOB Snapshot Scrubber (Observation Index)",
            min_value=1,
            max_value=len(sess_df),
            value=len(sess_df) // 2,
            key="mi_snap",
        )

    snap = sess_df.iloc[snap_idx - 1]
    spread_bps = float(snap.get("spread_bps", 0.0))
    obi_10 = float(snap["order_imbalance_10"])
    mp_diff = float(snap.get("microprice_difference", 0.0))
    depth_ratio = float(snap.get("depth_ratio", 1.0))
    vol_10 = float(snap.get("volatility_10", 0.0))

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi("MID PRICE", f"{float(snap['mid_price']):.3f}", str(snap.get("time_label", "")), accent=PALETTE["accent"])
    with c2:
        render_kpi("MICROPRICE Δ", f"{mp_diff:+.4f}", "vs mid", delta_kind="pos" if mp_diff >= 0 else "neg", accent=PALETTE["emerald"] if mp_diff >= 0 else PALETTE["rose"])
    with c3:
        render_kpi("SPREAD", f"{spread_bps:.2f} bps", f"Raw {float(snap['spread']):.3f}", accent=PALETTE["amber"])
    with c4:
        render_kpi("OBI-10", f"{obi_10:+.4f}", "Depth skew", accent=PALETTE["emerald"] if obi_10 >= 0 else PALETTE["rose"])
    with c5:
        render_kpi("DEPTH RATIO", f"{depth_ratio:.2f}x", "Bid / Ask", accent=PALETTE["indigo"])
    with c6:
        render_kpi("VOL (10)", f"{vol_10 * 10_000:.2f} bp", "Rolling std", accent=PALETTE["accent"])

    # 01 / Interactive 10-Level Limit Order Book
    render_section(
        "01",
        f"Limit Order Book — {symbol} · {snap.get('time_label', '')} (Obs #{snap_idx})",
        f"Bid 10-Lv: {int(snap.get('bid_depth_10', 0)):,}  |  Ask 10-Lv: {int(snap.get('ask_depth_10', 0)):,}",
    )
    lob_left, lob_right = st.columns([1.3, 1.0])
    with lob_left:
        with st.container(border=True):
            bid_prices = [float(snap[f"bid_price_{i}"]) for i in range(1, 11) if f"bid_price_{i}" in snap]
            bid_qtys = [int(snap[f"bid_qty_{i}"]) for i in range(1, 11) if f"bid_qty_{i}" in snap]
            ask_prices = [float(snap[f"ask_price_{i}"]) for i in range(1, 11) if f"ask_price_{i}" in snap]
            ask_qtys = [int(snap[f"ask_qty_{i}"]) for i in range(1, 11) if f"ask_qty_{i}" in snap]

            bid_cum = np.cumsum(bid_qtys)
            ask_cum = np.cumsum(ask_qtys)

            fig_depth = go.Figure()
            fig_depth.add_trace(
                go.Scatter(
                    x=bid_prices[::-1],
                    y=bid_cum[::-1],
                    name="Cumulative Bid Depth",
                    mode="lines",
                    line=dict(color=PALETTE["emerald"], width=2.2, shape="hv"),
                    fill="tozeroy",
                    fillcolor="rgba(16, 185, 129, 0.18)",
                    hovertemplate="Bid %{x:.2f}<br>Cum Qty: %{y:,}<extra></extra>",
                )
            )
            fig_depth.add_trace(
                go.Scatter(
                    x=ask_prices,
                    y=ask_cum,
                    name="Cumulative Ask Depth",
                    mode="lines",
                    line=dict(color=PALETTE["rose"], width=2.2, shape="hv"),
                    fill="tozeroy",
                    fillcolor="rgba(244, 63, 94, 0.18)",
                    hovertemplate="Ask %{x:.2f}<br>Cum Qty: %{y:,}<extra></extra>",
                )
            )
            fig_depth.add_vline(
                x=float(snap["mid_price"]),
                line_width=1.4,
                line_dash="dash",
                line_color=PALETTE["accent"],
                annotation_text=f"Mid {float(snap['mid_price']):.3f}",
                annotation_font=dict(family="JetBrains Mono, monospace", size=10.5, color=PALETTE["accent"]),
            )
            style_plotly_fig(
                fig_depth,
                title="Cumulative Order Book Depth Curve",
                height=440,
                x_title="Limit Price",
                y_title="Cumulative Shares",
                show_legend=True,
            )
            st.plotly_chart(fig_depth, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with lob_right:
        _render_dom_ladder(snap, levels=10)

    # 02 / Intraday Microstructure Tabs
    render_section("02", "Intraday Microstructure Dynamics", f"{symbol} · {session_date} ({len(sess_df)} snapshots)")
    t1, t2, t3, t4 = st.tabs([
        "Price & Microprice",
        "Imbalance & Spread",
        "Volatility & Returns",
        "Signal Correlations",
    ])
    x_t = sess_df["time_label"]

    with t1:
        with st.container(border=True):
            fig_pm = go.Figure()
            fig_pm.add_trace(
                go.Scatter(
                    x=x_t, y=sess_df["mid_price"], name="Mid Price",
                    line=dict(color=PALETTE["accent"], width=2.0),
                )
            )
            if "microprice" in sess_df.columns:
                fig_pm.add_trace(
                    go.Scatter(
                        x=x_t, y=sess_df["microprice"], name="Microprice",
                        line=dict(color=PALETTE["amber"], width=1.3, dash="dot"),
                    )
                )
            fig_pm.add_vline(x=snap["time_label"], line_dash="dash", line_color="rgba(248,250,252,0.45)", line_width=1.2)
            style_plotly_fig(fig_pm, title=f"{symbol} Mid Price vs Microprice", height=350, show_legend=True)
            fig_pm.update_layout(hovermode="x unified")
            fig_pm.update_yaxes(range=_format_price_axis(sess_df["mid_price"]))
            fig_pm.update_xaxes(nticks=10)
            st.plotly_chart(fig_pm, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with t2:
        with st.container(border=True):
            fig_is = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09, row_heights=[0.55, 0.45])
            obi_colors = [PALETTE["emerald"] if v >= 0 else PALETTE["rose"] for v in sess_df["order_imbalance_10"]]
            fig_is.add_trace(
                go.Bar(x=x_t, y=sess_df["order_imbalance_10"], name="OBI-10", marker_color=obi_colors, opacity=0.85),
                row=1, col=1,
            )
            fig_is.add_trace(
                go.Scatter(x=x_t, y=sess_df["spread_bps"], name="Spread (bps)", line=dict(color=PALETTE["amber"], width=1.7), fill="tozeroy", fillcolor="rgba(245,158,11,0.08)"),
                row=2, col=1,
            )
            style_plotly_fig(fig_is, title="Order Imbalance & Bid-Ask Spread (bps)", height=390, show_legend=True)
            fig_is.update_yaxes(title_text="OBI-10", row=1, col=1, gridcolor=PALETTE["grid"], tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#64748B"))
            fig_is.update_yaxes(title_text="bps", row=2, col=1, gridcolor=PALETTE["grid"], tickfont=dict(family="JetBrains Mono, monospace", size=10, color="#64748B"))
            fig_is.update_xaxes(nticks=10, showgrid=False, row=2, col=1)
            st.plotly_chart(fig_is, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with t3:
        with st.container(border=True):
            fig_vr = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.09)
            if "volatility_10" in sess_df.columns:
                fig_vr.add_trace(
                    go.Scatter(x=x_t, y=sess_df["volatility_10"] * 10_000, name="Vol-10 (bps)", line=dict(color=PALETTE["indigo"], width=1.9)),
                    row=1, col=1,
                )
            if "volatility_5" in sess_df.columns:
                fig_vr.add_trace(
                    go.Scatter(x=x_t, y=sess_df["volatility_5"] * 10_000, name="Vol-5 (bps)", line=dict(color=PALETTE["accent"], width=1.2), opacity=0.75),
                    row=1, col=1,
                )
            if "return_5" in sess_df.columns:
                fig_vr.add_trace(
                    go.Scatter(x=x_t, y=sess_df["return_5"] * 10_000, name="Return-5 (bps)", line=dict(color=PALETTE["emerald"], width=1.5)),
                    row=2, col=1,
                )
            style_plotly_fig(fig_vr, title="Rolling Volatility & 5-Step Returns (bps)", height=390, show_legend=True)
            fig_vr.update_xaxes(nticks=10, showgrid=False, row=2, col=1)
            st.plotly_chart(fig_vr, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with t4:
        corr_cols = [
            c for c in [
                "relative_spread", "order_imbalance_1", "order_imbalance_10",
                "depth_ratio", "microprice_difference", "return_1", "return_5",
                "volatility_5", "volatility_10", "future_mid_return_5",
            ]
            if c in sess_df.columns
        ]
        corr = sess_df[corr_cols].corr()
        short_labels = [
            c.replace("order_imbalance", "obi").replace("microprice_difference", "mp_diff")
            .replace("relative_spread", "rel_spr").replace("future_mid_return_5", "fwd_ret5")
            .replace("volatility", "vol").replace("depth_ratio", "depth_r")
            for c in corr_cols
        ]
        with st.container(border=True):
            fig_corr = go.Figure(
                go.Heatmap(
                    z=corr.values,
                    x=short_labels,
                    y=short_labels,
                    zmin=-1,
                    zmax=1,
                    colorscale=[[0.0, "#F43F5E"], [0.5, "#0F172A"], [1.0, "#38BDF8"]],
                    text=np.round(corr.values, 2),
                    texttemplate="%{text}",
                    textfont=dict(family="JetBrains Mono, monospace", size=10, color="#F8FAFC"),
                    hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
                )
            )
            style_plotly_fig(fig_corr, title=f"Feature Correlation Matrix ({symbol} · {session_date})", height=430)
            fig_corr.update_yaxes(autorange="reversed", showgrid=False)
            fig_corr.update_xaxes(showgrid=False)
            st.plotly_chart(fig_corr, width="stretch", theme=None, config=PLOTLY_CONFIG)

    # 03 / Window records around scrubbed snapshot
    render_section("03", "Snapshot Context Window", "10 observations centered around scrubbed index")
    lo = max(0, snap_idx - 6)
    hi = min(len(sess_df), snap_idx + 5)
    display_cols = [
        c for c in [
            "observation_index", "time_label", "mid_price", "microprice", "spread_bps",
            "order_imbalance_10", "bid_depth_10", "ask_depth_10", "volatility_10", "target_direction_5",
        ]
        if c in sess_df.columns
    ]
    st.dataframe(sess_df.iloc[lo:hi][display_cols], width="stretch", hide_index=True)


# ============================================================================
# PAGE 3 — MODEL LAB (LIVE ML EVALUATION + SIGNAL SANDBOX)
# ============================================================================


def render_model_lab(df: pd.DataFrame) -> None:
    render_topbar(
        kicker="VQ // MODEL LAB",
        title="Predictive Model Evaluation & Sandbox",
        subtitle="Out-of-sample benchmarking of Logistic Regression and Random Forest classifiers with live inference.",
        badges=[
            ("OOS: 2026-01-08 → 09", "live"),
            ("3-CLASS: DOWN / FLAT / UP", ""),
        ],
    )

    art = load_ml_artifacts()
    eval_res = evaluate_models()
    if art is None or eval_res is None:
        st.error("Model artifacts (`models/*.pkl`, `data/X_test.csv`, `data/y_test.csv`) are missing.")
        return

    lr_res = eval_res["models"]["Logistic Regression"]
    rf_res = eval_res["models"]["Random Forest"]
    base_acc = eval_res["baseline_acc"]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi(
            "RF ACCURACY",
            f"{rf_res['accuracy'] * 100:.2f}%",
            f"Bal. Acc: {rf_res['balanced_accuracy'] * 100:.1f}%",
            delta=f"{(rf_res['accuracy'] - base_acc) * 100:+.1f} pp",
            delta_kind="pos" if rf_res["accuracy"] > base_acc else "neg",
            accent=PALETTE["emerald"],
        )
    with k2:
        render_kpi(
            "LR ACCURACY",
            f"{lr_res['accuracy'] * 100:.2f}%",
            f"Bal. Acc: {lr_res['balanced_accuracy'] * 100:.1f}%",
            delta=f"{(lr_res['accuracy'] - base_acc) * 100:+.1f} pp",
            delta_kind="pos" if lr_res["accuracy"] > base_acc else "neg",
            accent=PALETTE["accent"],
        )
    with k3:
        render_kpi(
            "MAJORITY BASELINE",
            f"{base_acc * 100:.2f}%",
            f"Always '{eval_res['majority_class']}'",
            accent=PALETTE["amber"],
        )
    with k4:
        render_kpi(
            "RF MACRO F1",
            f"{rf_res['f1_macro']:.3f}",
            f"Weighted: {rf_res['f1_weighted']:.3f}",
            accent=PALETTE["emerald"],
        )
    with k5:
        render_kpi(
            "LR MACRO F1",
            f"{lr_res['f1_macro']:.3f}",
            f"n = {eval_res['n_test']:,} samples",
            accent=PALETTE["indigo"],
        )

    # 01 / Confusion Matrices & Class Metrics
    render_section("01", "Confusion Matrices & Per-Class Performance", "Toggle normalization to inspect recall balance")
    norm_mode = st.toggle("Normalize Confusion Matrices (Row %)", value=True, key="ml_norm")
    cm_l, cm_r = st.columns(2)
    for col, m_name, m_res in [
        (cm_l, "Random Forest", rf_res),
        (cm_r, "Logistic Regression", lr_res),
    ]:
        with col:
            with st.container(border=True):
                raw_cm = m_res["cm"].astype(float)
                if norm_mode:
                    row_sums = np.maximum(raw_cm.sum(axis=1, keepdims=True), 1.0)
                    z_vals = (raw_cm / row_sums) * 100
                    text_vals = [[f"{z_vals[i, j]:.1f}%<br>({int(raw_cm[i, j])})" for j in range(3)] for i in range(3)]
                    suffix = "%"
                else:
                    z_vals = raw_cm
                    text_vals = [[f"{int(raw_cm[i, j]):,}" for j in range(3)] for i in range(3)]
                    suffix = ""
                fig_cm = go.Figure(
                    go.Heatmap(
                        z=z_vals,
                        x=[f"Pred {c}" for c in CLASS_LABELS],
                        y=[f"True {c}" for c in CLASS_LABELS],
                        colorscale=[[0.0, "#0C1220"], [0.5, "#1E3A5F"], [1.0, "#38BDF8"]],
                        text=text_vals,
                        texttemplate="%{text}",
                        textfont=dict(family="JetBrains Mono, monospace", size=11.5, color="#F8FAFC"),
                        showscale=False,
                        hovertemplate="%{y} → %{x}: %{z:.1f}" + suffix + "<extra></extra>",
                    )
                )
                style_plotly_fig(fig_cm, title=f"{m_name}  ·  Acc {m_res['accuracy']*100:.1f}%", height=320)
                fig_cm.update_yaxes(autorange="reversed", showgrid=False)
                fig_cm.update_xaxes(showgrid=False)
                st.plotly_chart(fig_cm, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with st.container(border=True):
        f1_fig = go.Figure()
        for m_name, m_res, color in [
            ("Random Forest", rf_res, PALETTE["emerald"]),
            ("Logistic Regression", lr_res, PALETTE["accent"]),
        ]:
            f1_fig.add_trace(
                go.Bar(
                    name=f"{m_name} F1",
                    x=CLASS_LABELS,
                    y=[m_res["report"][lbl]["f1-score"] for lbl in CLASS_LABELS],
                    marker_color=color,
                    text=[f"{m_res['report'][lbl]['f1-score']:.3f}" for lbl in CLASS_LABELS],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono, monospace", size=11, color="#CBD5E1"),
                )
            )
        style_plotly_fig(f1_fig, title="Per-Class F1-Score Comparison", height=290, show_legend=True, y_title="F1 Score")
        f1_fig.update_layout(barmode="group")
        f1_fig.update_yaxes(range=[0, 0.65])
        st.plotly_chart(f1_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

    # 02 / Feature Importance & LR Coefficients
    render_section("02", "Feature Importance & Coefficient Signals", "14 engineered microstructure features")
    fi_l, fi_r = st.columns([1.15, 1.0])
    with fi_l:
        with st.container(border=True):
            fi_df = eval_res["feature_importance"].sort_values("Importance", ascending=True)
            fig_fi = go.Figure(
                go.Bar(
                    x=fi_df["Importance"],
                    y=fi_df["Feature"],
                    orientation="h",
                    marker=dict(
                        color=fi_df["Importance"],
                        colorscale=[[0, "#1E293B"], [0.5, "#38BDF8"], [1, "#10B981"]],
                    ),
                    text=[f"{v:.3f}" for v in fi_df["Importance"]],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono, monospace", size=10.5, color="#CBD5E1"),
                )
            )
            style_plotly_fig(fig_fi, title="Random Forest Feature Importance", height=410)
            fig_fi.update_xaxes(range=[0, float(fi_df["Importance"].max()) * 1.24])
            fig_fi.update_yaxes(showgrid=False)
            st.plotly_chart(fig_fi, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with fi_r:
        with st.container(border=True):
            coef_class = st.segmented_control(
                "LR Coefficient Class",
                ["UP", "FLAT", "DOWN"],
                default="UP",
                key="ml_coef_cls",
                label_visibility="collapsed",
            ) or "UP"
            coef_df = eval_res["lr_coef"].sort_values(coef_class, ascending=True)
            c_colors = [PALETTE["emerald"] if v >= 0 else PALETTE["rose"] for v in coef_df[coef_class]]
            fig_coef = go.Figure(
                go.Bar(
                    x=coef_df[coef_class],
                    y=coef_df["Feature"],
                    orientation="h",
                    marker_color=c_colors,
                    text=[f"{v:+.3f}" for v in coef_df[coef_class]],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono, monospace", size=10, color="#CBD5E1"),
                )
            )
            fig_coef.add_vline(x=0, line_width=1, line_color="rgba(148,163,184,0.35)")
            style_plotly_fig(fig_coef, title=f"Logistic Regression Coefs ({coef_class})", height=370)
            cmax = max(float(coef_df[coef_class].abs().max()), 0.1)
            fig_coef.update_xaxes(range=[-cmax * 1.35, cmax * 1.35])
            fig_coef.update_yaxes(showgrid=False)
            st.plotly_chart(fig_coef, width="stretch", theme=None, config=PLOTLY_CONFIG)

    # 03 / Confidence Distribution & Live Signal Sandbox
    render_section("03", "Interactive Signal Sandbox", "Adjust microstructure inputs to run live LR + RF inference")
    sb_left, sb_right = st.columns([1.15, 1.0])
    feature_cols = art["feature_columns"]
    X_test = art["X_test"]
    medians = X_test.median()

    with sb_left:
        with st.container(border=True):
            st.markdown('<div class="vq-card-title">What-If Feature Controls (Other features held at test median)</div>', unsafe_allow_html=True)
            key_sliders = [
                ("order_imbalance_10", "Order Imbalance (10-Lv)"),
                ("order_imbalance_1", "Order Imbalance (Best Quote)"),
                ("relative_spread", "Relative Spread"),
                ("depth_ratio", "Depth Ratio (Bid/Ask)"),
                ("relative_microprice_difference", "Rel. Microprice Diff"),
                ("return_5", "5-Step Return"),
                ("volatility_10", "Volatility (10-Step)"),
            ]
            input_vals = {col: float(medians[col]) for col in feature_cols}
            sc1, sc2 = st.columns(2)
            for idx, (col, label) in enumerate(key_sliders):
                if col not in X_test.columns:
                    continue
                q01 = float(X_test[col].quantile(0.01))
                q99 = float(X_test[col].quantile(0.99))
                val = float(medians[col])
                target_col = sc1 if idx % 2 == 0 else sc2
                with target_col:
                    input_vals[col] = st.slider(
                        label,
                        min_value=q01,
                        max_value=q99,
                        value=min(max(val, q01), q99),
                        format="%.5f",
                        key=f"sb_{col}",
                    )

    sample_df = pd.DataFrame([input_vals])[feature_cols]
    sample_scaled = pd.DataFrame(art["scaler"].transform(sample_df), columns=feature_cols)
    lr_proba = art["lr_model"].predict_proba(sample_scaled)[0]
    rf_proba = art["rf_model"].predict_proba(sample_df)[0]

    with sb_right:
        def _pred_block(title: str, proba: np.ndarray) -> str:
            top_i = int(np.argmax(proba))
            top_lbl = CLASS_LABELS[top_i]
            top_col = {"UP": PALETTE["emerald"], "FLAT": PALETTE["amber"], "DOWN": PALETTE["rose"]}[top_lbl]
            bars = []
            for i, lbl in enumerate(CLASS_LABELS):
                p = float(proba[i]) * 100
                c = {"UP": PALETTE["emerald"], "FLAT": PALETTE["amber"], "DOWN": PALETTE["rose"]}[lbl]
                bars.append(
                    f'<div class="vq-prob-row">'
                    f'<span style="color:#CBD5E1;font-weight:600;">{lbl}</span>'
                    f'<div class="vq-prob-track"><div class="vq-prob-fill" style="width:{p:.1f}%;background:{c};"></div></div>'
                    f'<span style="text-align:right;color:#E2E8F0;">{p:.1f}%</span>'
                    f'</div>'
                )
            return (
                f'<div class="vq-pred-card" style="margin-bottom:12px;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<span class="vq-card-title" style="margin:0;">{title}</span>'
                f'<span class="vq-delta" style="color:{top_col};background:rgba(148,163,184,0.12);">{top_lbl} · {proba[top_i]*100:.1f}%</span>'
                f'</div>'
                f'{"".join(bars)}'
                f'</div>'
            )

        st.markdown(
            _pred_block("RANDOM FOREST INFERENCE", rf_proba)
            + _pred_block("LOGISTIC REGRESSION INFERENCE", lr_proba),
            unsafe_allow_html=True,
        )

    # Confidence histogram
    with st.container(border=True):
        correct_mask = rf_res["preds"] == art["y_test"].values
        fig_conf = go.Figure()
        fig_conf.add_trace(
            go.Histogram(
                x=rf_res["max_conf"][correct_mask],
                name="Correct",
                nbinsx=28,
                marker_color=PALETTE["emerald"],
                opacity=0.68,
            )
        )
        fig_conf.add_trace(
            go.Histogram(
                x=rf_res["max_conf"][~correct_mask],
                name="Incorrect",
                nbinsx=28,
                marker_color=PALETTE["rose"],
                opacity=0.58,
            )
        )
        style_plotly_fig(
            fig_conf,
            title="Random Forest Max-Probability Confidence (Correct vs Incorrect)",
            height=265,
            show_legend=True,
            x_title="Predicted Probability of Top Class",
            y_title="Observations",
        )
        fig_conf.update_layout(barmode="overlay")
        st.plotly_chart(fig_conf, width="stretch", theme=None, config=PLOTLY_CONFIG)


# ============================================================================
# PAGE 4 — BACKTEST LAB
# ============================================================================


def render_backtest_lab() -> None:
    bt = load_backtest_trades()
    render_topbar(
        kicker="VQ // BACKTEST LAB",
        title="Strategy Backtest & Cost Attribution",
        subtitle="Out-of-sample equity curves, drawdown diagnostics, and interactive transaction-cost sensitivity.",
        badges=[
            ("SIMULATED EXECUTION", "sim"),
            ("OOS: 2026-01-08 → 09", "live"),
        ],
    )
    render_disclaimer_strip()

    if bt is None:
        st.error("`data/backtest_trades.csv` was not found.")
        return

    sim_c1, sim_c2 = st.columns([1.8, 1.0])
    with sim_c1:
        cost_bps = st.slider(
            "Simulated Transaction Cost (bps per unit turnover — repo baseline: 5.0 bps)",
            min_value=0.0,
            max_value=15.0,
            value=5.0,
            step=0.5,
            key="bt_cost_bps",
        )
    with sim_c2:
        show_bench = st.toggle("Show Long-Only Benchmark", value=True, key="bt_bench")

    sim = bt.copy()
    sim["sim_cost"] = sim["turnover"] * (cost_bps / 10_000.0)
    sim["sim_net_ret"] = sim["strategy_return_gross"] - sim["sim_cost"]
    sim["sim_equity"] = (1.0 + sim["sim_net_ret"]).cumprod()
    sim["gross_equity"] = (1.0 + sim["strategy_return_gross"]).cumprod()
    sim["bench_equity"] = (1.0 + sim["long_only_return"]).cumprod()
    sim["sim_peak"] = sim["sim_equity"].cummax()
    sim["sim_drawdown"] = (sim["sim_equity"] / sim["sim_peak"]) - 1.0

    net_pct = (float(sim["sim_equity"].iloc[-1]) - 1.0) * 100
    gross_pct = (float(sim["gross_equity"].iloc[-1]) - 1.0) * 100
    bench_pct = (float(sim["bench_equity"].iloc[-1]) - 1.0) * 100
    cost_pct = float(sim["sim_cost"].sum()) * 100
    max_dd_pct = float(sim["sim_drawdown"].min()) * 100
    active_trades = int((sim["position"] != 0).sum())
    win_rate = float((sim.loc[sim["position"] != 0, "strategy_return_gross"] > 0).mean() * 100) if active_trades else 0.0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi("NET RETURN", f"{net_pct:+.2f}%", f"@ {cost_bps:.1f} bps", delta_kind="pos" if net_pct >= 0 else "neg", accent=PALETTE["emerald"] if net_pct >= 0 else PALETTE["rose"])
    with k2:
        render_kpi("GROSS RETURN", f"{gross_pct:+.2f}%", "Pre-cost equity", accent=PALETTE["indigo"])
    with k3:
        render_kpi("TOTAL TX COST", f"-{cost_pct:.2f}%", f"{int((sim['turnover']>0).sum())} rebalances", accent=PALETTE["amber"])
    with k4:
        render_kpi("MAX DRAWDOWN", f"{max_dd_pct:.2f}%", "Peak-to-trough", accent=PALETTE["rose"])
    with k5:
        render_kpi("ACTIVE SIGNALS", f"{active_trades}", f"Hit: {win_rate:.1f}%", accent=PALETTE["accent"])
    with k6:
        render_kpi("LONG-ONLY", f"{bench_pct:+.2f}%", "Benchmark", accent=PALETTE["emerald"])

    # 01 / Equity Curve
    render_section("01", "Equity Curve vs Benchmark", f"Compounded across {len(sim):,} out-of-sample steps")
    with st.container(border=True):
        fig_eq = go.Figure()
        fig_eq.add_trace(
            go.Scatter(
                x=sim["step"], y=sim["sim_equity"], name=f"Net Strategy ({cost_bps:.1f} bps)",
                line=dict(color=PALETTE["accent"], width=2.4),
            )
        )
        fig_eq.add_trace(
            go.Scatter(
                x=sim["step"], y=sim["gross_equity"], name="Gross Strategy (0 bps)",
                line=dict(color=PALETTE["indigo"], width=1.6, dash="dash"),
            )
        )
        if show_bench:
            fig_eq.add_trace(
                go.Scatter(
                    x=sim["step"], y=sim["bench_equity"], name="Long-Only Benchmark",
                    line=dict(color=PALETTE["emerald"], width=1.6),
                    opacity=0.85,
                )
            )
        fig_eq.add_hline(y=1.0, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.35)")
        style_plotly_fig(
            fig_eq,
            title="Cumulative Portfolio Equity (Base = 1.000)",
            height=360,
            x_title="Backtest Observation Step",
            y_title="Equity Multiple",
            show_legend=True,
        )
        fig_eq.update_layout(hovermode="x unified")
        st.plotly_chart(fig_eq, width="stretch", theme=None, config=PLOTLY_CONFIG)

    # 02 / Drawdown & Cost Waterfall
    render_section("02", "Drawdown & Return Attribution", "Visualizing friction drag on short-horizon microstructure signals")
    d_l, d_r = st.columns([1.35, 1.0])
    with d_l:
        with st.container(border=True):
            fig_dd = go.Figure(
                go.Scatter(
                    x=sim["step"],
                    y=sim["sim_drawdown"] * 100,
                    fill="tozeroy",
                    fillcolor="rgba(244, 63, 94, 0.20)",
                    line=dict(color=PALETTE["rose"], width=1.8),
                    name="Drawdown",
                    hovertemplate="Step %{x}<br>Drawdown: %{y:.2f}%<extra></extra>",
                )
            )
            style_plotly_fig(fig_dd, title="Underwater Drawdown (%)", height=310, x_title="Observation Step", y_title="Drawdown (%)")
            st.plotly_chart(fig_dd, width="stretch", theme=None, config=PLOTLY_CONFIG)

    with d_r:
        with st.container(border=True):
            gross_sum = float(sim["strategy_return_gross"].sum()) * 100
            cost_sum = -float(sim["sim_cost"].sum()) * 100
            net_sum = gross_sum + cost_sum
            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=["relative", "relative", "total"],
                    x=["Gross Sum", "Tx Costs", "Net Sum"],
                    y=[gross_sum, cost_sum, net_sum],
                    text=[f"{gross_sum:+.2f}%", f"{cost_sum:+.2f}%", f"{net_sum:+.2f}%"],
                    textposition="outside",
                    textfont=dict(family="JetBrains Mono, monospace", size=11, color="#E2E8F0"),
                    connector=dict(line=dict(color="rgba(148,163,184,0.28)", width=1)),
                    increasing=dict(marker=dict(color=PALETTE["emerald"])),
                    decreasing=dict(marker=dict(color=PALETTE["rose"])),
                    totals=dict(marker=dict(color=PALETTE["accent"])),
                )
            )
            style_plotly_fig(fig_wf, title="Additive P&L Attribution (%)", height=310)
            st.plotly_chart(fig_wf, width="stretch", theme=None, config=PLOTLY_CONFIG)

    # 03 / Per-Instrument Attribution & Execution Log
    render_section("03", "Per-Instrument Breakdown & Execution Log", "Filterable simulated order records")
    by_sym = (
        sim.groupby("symbol")
        .agg(
            Signals=("position", lambda s: int((s != 0).sum())),
            Gross_Pct=("strategy_return_gross", lambda s: float(s.sum() * 100)),
            Cost_Pct=("sim_cost", lambda s: float(s.sum() * 100)),
            Net_Pct=("sim_net_ret", lambda s: float(s.sum() * 100)),
        )
        .reset_index()
    )
    with st.container(border=True):
        fig_sym = go.Figure()
        fig_sym.add_trace(
            go.Bar(name="Gross Return %", x=by_sym["symbol"], y=by_sym["Gross_Pct"], marker_color=PALETTE["indigo"])
        )
        fig_sym.add_trace(
            go.Bar(
                name="Net Return %",
                x=by_sym["symbol"],
                y=by_sym["Net_Pct"],
                marker_color=[PALETTE["emerald"] if v >= 0 else PALETTE["rose"] for v in by_sym["Net_Pct"]],
            )
        )
        fig_sym.add_hline(y=0, line_width=1, line_color="rgba(148,163,184,0.35)")
        style_plotly_fig(fig_sym, title="Gross vs Net Return by Instrument (%)", height=290, show_legend=True)
        fig_sym.update_layout(barmode="group")
        st.plotly_chart(fig_sym, width="stretch", theme=None, config=PLOTLY_CONFIG)

    fl1, fl2, fl3 = st.columns([1.2, 1.0, 1.0])
    with fl1:
        sym_filter = st.multiselect("Filter Instruments", sorted(sim["symbol"].unique()), default=sorted(sim["symbol"].unique()), key="bt_syms")
    with fl2:
        active_only = st.toggle("Active Signals Only", value=True, key="bt_active")
    log_df = sim[sim["symbol"].isin(sym_filter)]
    if active_only:
        log_df = log_df[log_df["position"] != 0]
    with fl3:
        st.download_button(
            "↓ Export Filtered Log",
            log_df.to_csv(index=False).encode("utf-8"),
            file_name="vectraquant_backtest_filtered.csv",
            mime="text/csv",
            width="stretch",
        )

    log_cols = [
        c for c in [
            "timestamp", "symbol", "mid_price", "predicted_direction", "actual_direction",
            "position", "turnover", "strategy_return_gross", "sim_cost", "sim_net_ret", "sim_equity",
        ]
        if c in log_df.columns
    ]
    st.dataframe(log_df[log_cols].head(200), width="stretch", hide_index=True)


# ============================================================================
# PAGE 5 — DATA OBSERVATORY
# ============================================================================


def render_data_observatory(df: pd.DataFrame) -> None:
    data_dict = load_data_dictionary()
    render_topbar(
        kicker="VQ // DATA OBSERVATORY",
        title="Dataset Registry & Data Dictionary",
        subtitle="Audit schema definitions, missingness, feature statistics, and export filtered subsets.",
        badges=[
            (f"{df.shape[0]:,} ROWS", "live"),
            (f"{df.shape[1]} COLUMNS", ""),
        ],
    )

    missing_total = int(df.isnull().sum().sum())
    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    date_span = f"{df['trading_date'].min()} → {df['trading_date'].max()}" if "trading_date" in df.columns else "—"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi("TOTAL ROWS", f"{df.shape[0]:,}", "Engineered LOB", accent=PALETTE["accent"])
    with k2:
        render_kpi("FEATURES", f"{df.shape[1]}", "Raw + derived", accent=PALETTE["indigo"])
    with k3:
        render_kpi("MISSING CELLS", f"{missing_total:,}", "Terminal horizon lags", accent=PALETTE["amber"])
    with k4:
        render_kpi("MEMORY FOOTPRINT", f"{mem_mb:.1f} MB", date_span, accent=PALETTE["emerald"])

    tab_dict, tab_reg, tab_exp = st.tabs(["Data Dictionary", "Feature Registry", "Dataset Explorer"])

    with tab_dict:
        if data_dict is None:
            st.info("`data/vectraquant_data_dictionary.csv` not found.")
        else:
            d1, d2 = st.columns([2.0, 1.0])
            with d1:
                search_q = st.text_input("Search column name or description", placeholder="e.g. bid_price, spread, imbalance...", key="dd_q")
            with d2:
                cats = ["All"] + sorted(data_dict["category"].dropna().unique().tolist())
                sel_cat = st.selectbox("Category", cats, key="dd_cat")
            dd = data_dict.copy()
            if sel_cat != "All":
                dd = dd[dd["category"] == sel_cat]
            if search_q:
                mask = (
                    dd["column_name"].astype(str).str.contains(search_q, case=False, na=False)
                    | dd["description"].astype(str).str.contains(search_q, case=False, na=False)
                )
                dd = dd[mask]
            st.caption(f"Showing {len(dd)} of {len(data_dict)} documented columns")
            st.dataframe(dd, width="stretch", hide_index=True)

    with tab_reg:
        reg_rows = []
        for col in df.columns:
            if col in {"timestamp_dt", "time_label"}:
                continue
            s = df[col]
            is_num = pd.api.types.is_numeric_dtype(s)
            reg_rows.append(
                {
                    "Feature": col,
                    "Dtype": str(s.dtype),
                    "Missing": int(s.isnull().sum()),
                    "Missing %": float(s.isnull().mean() * 100),
                    "Min": float(s.min()) if is_num else None,
                    "Mean": float(s.mean()) if is_num else None,
                    "Std": float(s.std()) if is_num else None,
                    "Max": float(s.max()) if is_num else None,
                }
            )
        reg_df = pd.DataFrame(reg_rows)
        st.dataframe(
            reg_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Missing %": st.column_config.ProgressColumn("Missing %", format="%.2f%%", min_value=0, max_value=100),
                "Min": st.column_config.NumberColumn("Min", format="%.4f"),
                "Mean": st.column_config.NumberColumn("Mean", format="%.4f"),
                "Std": st.column_config.NumberColumn("Std", format="%.4f"),
                "Max": st.column_config.NumberColumn("Max", format="%.4f"),
            },
        )

    with tab_exp:
        e1, e2, e3 = st.columns([1.2, 1.0, 1.0])
        with e1:
            exp_syms = st.multiselect("Instruments", sorted(df["symbol"].unique()), default=sorted(df["symbol"].unique()), key="exp_syms")
        with e2:
            exp_dir = st.multiselect("Target Direction", ["UP", "FLAT", "DOWN"], default=["UP", "FLAT", "DOWN"], key="exp_dir")
        with e3:
            n_rows = st.slider("Preview Rows", 25, 500, 100, 25, key="exp_rows")

        exp_df = df[df["symbol"].isin(exp_syms)]
        if "target_direction_5" in exp_df.columns and exp_dir:
            exp_df = exp_df[exp_df["target_direction_5"].isin(exp_dir)]

        st.caption(f"Filtered records: **{len(exp_df):,}** rows (previewing top {min(n_rows, len(exp_df))})")
        st.dataframe(exp_df.drop(columns=["timestamp_dt"], errors="ignore").head(n_rows), width="stretch", hide_index=True)

        st.download_button(
            "↓ EXPORT FILTERED CSV",
            exp_df.drop(columns=["timestamp_dt"], errors="ignore").to_csv(index=False).encode("utf-8"),
            file_name="vectraquant_filtered_data.csv",
            mime="text/csv",
        )

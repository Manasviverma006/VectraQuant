"""Generate the VectraQuant synthetic Limit Order Book (LOB) dataset.

Produces:
  1. vectraquant_synthetic_order_book.csv  (10,000 rows x 57 columns)
  2. vectraquant_data_dictionary.csv       (column schema & explanations)
  3. README.txt                            (methodology, assumptions, limitations)

All instruments, exchange identifiers, prices, quantities, and timestamps are
100% synthetic and intended solely for quantitative finance learning, EDA,
feature engineering, and machine learning prototyping.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RANDOM_SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parent

EXCHANGE_CODE = "VQEX"
COUNTRY_CODE = "SIMULATED"

TRADING_DATES = [
    date(2026, 1, 5),
    date(2026, 1, 6),
    date(2026, 1, 7),
    date(2026, 1, 8),
    date(2026, 1, 9),
]
SESSION_START = time(9, 30, 0)
SNAPSHOT_INTERVAL_SECONDS = 5
OBSERVATIONS_PER_DAY = 400
N_LEVELS = 10

TARGET_HORIZON = 5
DIRECTION_THRESHOLD = 0.00025  # 2.5 basis points neutral band


@dataclass(frozen=True)
class InstrumentSpec:
    instrument_id: str
    symbol: str
    company_name: str
    tick_size: Decimal
    initial_price: float
    base_vol_ticks: float      # Typical per-step latent volatility in ticks
    mean_spread_ticks: float   # Baseline bid-ask spread in ticks
    base_qty_level1: float     # Typical top-of-book order size (shares)
    qty_growth_per_level: float
    qty_sigma: float           # Lognormal dispersion for level sizes
    gap_two_tick_prob: float   # Probability of a 2-tick gap between deeper levels
    flow_persistence: float    # AR(1) persistence of order-flow pressure
    flow_impact_ticks: float   # How strongly order flow nudges latent price (ticks)


INSTRUMENTS: List[InstrumentSpec] = [
    InstrumentSpec(
        instrument_id="VQ001",
        symbol="ALPHATECH",
        company_name="Alpha Technologies",
        tick_size=Decimal("0.01"),
        initial_price=120.00,
        base_vol_ticks=1.9,
        mean_spread_ticks=1.5,
        base_qty_level1=180.0,
        qty_growth_per_level=0.22,
        qty_sigma=0.42,
        gap_two_tick_prob=0.14,
        flow_persistence=0.72,
        flow_impact_ticks=0.58,
    ),
    InstrumentSpec(
        instrument_id="VQ002",
        symbol="NORTHBANK",
        company_name="North Bank",
        tick_size=Decimal("0.01"),
        initial_price=65.00,
        base_vol_ticks=1.1,
        mean_spread_ticks=1.2,
        base_qty_level1=360.0,
        qty_growth_per_level=0.28,
        qty_sigma=0.35,
        gap_two_tick_prob=0.05,
        flow_persistence=0.76,
        flow_impact_ticks=0.40,
    ),
    InstrumentSpec(
        instrument_id="VQ003",
        symbol="GREENENERGY",
        company_name="Green Energy",
        tick_size=Decimal("0.05"),
        initial_price=88.50,
        base_vol_ticks=0.95,
        mean_spread_ticks=1.7,
        base_qty_level1=130.0,
        qty_growth_per_level=0.20,
        qty_sigma=0.48,
        gap_two_tick_prob=0.20,
        flow_persistence=0.68,
        flow_impact_ticks=0.35,
    ),
    InstrumentSpec(
        instrument_id="VQ004",
        symbol="METALWORKS",
        company_name="Metal Works",
        tick_size=Decimal("0.05"),
        initial_price=42.25,
        base_vol_ticks=0.75,
        mean_spread_ticks=1.4,
        base_qty_level1=240.0,
        qty_growth_per_level=0.25,
        qty_sigma=0.44,
        gap_two_tick_prob=0.12,
        flow_persistence=0.74,
        flow_impact_ticks=0.28,
    ),
    InstrumentSpec(
        instrument_id="VQ005",
        symbol="URBANRETAIL",
        company_name="Urban Retail",
        tick_size=Decimal("0.01"),
        initial_price=34.80,
        base_vol_ticks=0.90,
        mean_spread_ticks=1.3,
        base_qty_level1=290.0,
        qty_growth_per_level=0.24,
        qty_sigma=0.38,
        gap_two_tick_prob=0.08,
        flow_persistence=0.70,
        flow_impact_ticks=0.34,
    ),
]


def decimal_places(tick: Decimal) -> int:
    """Return number of decimal places implied by a Decimal tick size."""
    exp = tick.normalize().as_tuple().exponent
    return max(0, -exp)


def format_tick_price(ticks: int, tick_size: Decimal, decimals: int) -> str:
    """Format an integer tick count as an exact decimal price string."""
    value = (Decimal(ticks) * tick_size).quantize(
        Decimal(10) ** -decimals, rounding=ROUND_HALF_UP
    )
    return f"{value:.{decimals}f}"


def compute_mid_and_spread(
    best_bid_ticks: int, best_ask_ticks: int, tick_size: Decimal
) -> tuple[Decimal, Decimal]:
    """Exact mid-price and spread computed from integer tick indices."""
    best_bid = Decimal(best_bid_ticks) * tick_size
    best_ask = Decimal(best_ask_ticks) * tick_size
    mid = (best_bid + best_ask) / Decimal(2)
    spread = best_ask - best_bid
    return mid, spread


def simulate_session(
    spec: InstrumentSpec,
    trading_date: date,
    open_price: float,
    rng: np.random.Generator,
) -> tuple[list[dict], float]:
    """Simulate one trading day (400 LOB snapshots) for a single instrument."""
    tick_float = float(spec.tick_size)
    decimals = decimal_places(spec.tick_size)
    mid_decimals = decimals + 1  # Half-tick mid-price can need 1 extra digit

    # Keep latent price in tick units so arithmetic stays clean and aligned.
    open_ticks = max(200, int(round(open_price / tick_float)))
    latent_ticks = float(open_ticks)
    anchor_ticks = float(open_ticks)

    # AR(1) state variables for realistic microstructure dynamics
    flow_state = rng.normal(0.0, 0.35)      # Positive = buying pressure
    log_vol_state = 0.0                     # Volatility clustering factor
    prev_imbalance = 0.0

    session_start_dt = datetime.combine(trading_date, SESSION_START)
    rows: list[dict] = []

    for obs_idx in range(1, OBSERVATIONS_PER_DAY + 1):
        frac = (obs_idx - 1) / (OBSERVATIONS_PER_DAY - 1)

        # Mild intraday U-shape: higher volatility & wider spreads near open/close
        u_shape = 1.0 + 0.32 * (2.0 * frac - 1.0) ** 2
        liquidity_mult = 1.0 - 0.16 * (2.0 * frac - 1.0) ** 2

        # Evolve volatility clustering state (stationary AR(1))
        log_vol_state = 0.88 * log_vol_state + rng.normal(0.0, 0.16)
        log_vol_state = float(np.clip(log_vol_state, -0.75, 0.85))
        step_vol = spec.base_vol_ticks * u_shape * np.exp(0.35 * log_vol_state)

        # Evolve latent order-flow pressure
        flow_shock = rng.normal(0.0, 0.58)
        flow_state = spec.flow_persistence * flow_state + flow_shock
        flow_state = float(np.clip(flow_state, -2.6, 2.6))

        # Advance latent price: order-flow push + mild mean reversion + noise
        if obs_idx > 1:
            mean_rev = -0.008 * (latent_ticks - anchor_ticks)
            flow_push = spec.flow_impact_ticks * (0.65 * flow_state + 0.35 * prev_imbalance)
            innovation = rng.normal(0.0, step_vol)
            latent_ticks = max(200.0, latent_ticks + mean_rev + flow_push + innovation)

        # Determine bid-ask spread in integer ticks (>= 1 tick always)
        stress = 0.25 * abs(flow_state) + 0.35 * max(0.0, log_vol_state)
        spread_raw = spec.mean_spread_ticks * u_shape + stress + rng.normal(0.0, 0.45)
        spread_ticks = int(np.clip(round(spread_raw), 1, 5))

        # Place best bid and best ask on integer tick grid centered on latent_ticks
        half_spread = spread_ticks / 2.0
        best_bid_ticks = int(np.floor(latent_ticks - half_spread + 0.5))
        best_ask_ticks = best_bid_ticks + spread_ticks

        # Ensure plenty of room below level 10 so all prices remain positive
        min_best_bid_ticks = 50
        if best_bid_ticks < min_best_bid_ticks:
            best_bid_ticks = min_best_bid_ticks
            best_ask_ticks = best_bid_ticks + spread_ticks

        # Build 10 strictly ordered price levels on each side
        bid_prices_ticks = [best_bid_ticks]
        ask_prices_ticks = [best_ask_ticks]
        for lvl in range(1, N_LEVELS):
            # Deeper levels occasionally skip a tick for realistic book sparsity
            lvl_gap_prob = spec.gap_two_tick_prob * (0.6 + 0.12 * lvl)
            bid_step = 1 + int(rng.random() < lvl_gap_prob)
            ask_step = 1 + int(rng.random() < lvl_gap_prob)
            bid_prices_ticks.append(bid_prices_ticks[-1] - bid_step)
            ask_prices_ticks.append(ask_prices_ticks[-1] + ask_step)

        # Build realistic positive integer order quantities biased by flow_state
        # Stronger pressure near top-of-book; tapers gracefully deeper in book.
        bid_qtys: list[int] = []
        ask_qtys: list[int] = []
        for lvl in range(N_LEVELS):
            depth_curve = 1.0 + spec.qty_growth_per_level * np.sqrt(lvl + 1)
            # Humped peak around levels 3-6, slight taper by level 10
            if lvl >= 6:
                depth_curve *= 1.0 - 0.04 * (lvl - 5)

            level_bias_weight = np.exp(-0.16 * lvl)
            bid_bias = np.exp(0.32 * flow_state * level_bias_weight)
            ask_bias = np.exp(-0.32 * flow_state * level_bias_weight)

            # Mild spread-widening thins top-of-book liquidity
            spread_thinning = 1.0 / (1.0 + 0.14 * (spread_ticks - 1) * level_bias_weight)

            mu_bid = np.log(spec.base_qty_level1 * depth_curve * liquidity_mult * bid_bias * spread_thinning)
            mu_ask = np.log(spec.base_qty_level1 * depth_curve * liquidity_mult * ask_bias * spread_thinning)

            bq = int(max(1, round(rng.lognormal(mean=mu_bid, sigma=spec.qty_sigma))))
            aq = int(max(1, round(rng.lognormal(mean=mu_ask, sigma=spec.qty_sigma))))
            bid_qtys.append(bq)
            ask_qtys.append(aq)

        # Derived features computed directly from final book values
        mid_dec, spread_dec = compute_mid_and_spread(
            best_bid_ticks, best_ask_ticks, spec.tick_size
        )
        bid_depth_10 = sum(bid_qtys)
        ask_depth_10 = sum(ask_qtys)
        order_imbalance_10 = (bid_depth_10 - ask_depth_10) / (bid_depth_10 + ask_depth_10)
        prev_imbalance = order_imbalance_10

        ts = session_start_dt + timedelta(seconds=(obs_idx - 1) * SNAPSHOT_INTERVAL_SECONDS)

        row: dict = {
            "instrument_id": spec.instrument_id,
            "symbol": spec.symbol,
            "company_name": spec.company_name,
            "exchange": EXCHANGE_CODE,
            "country": COUNTRY_CODE,
            "trading_date": trading_date.isoformat(),
            "observation_index": obs_idx,
            "timestamp": ts.isoformat(),
            "tick_size": f"{spec.tick_size:.{decimals}f}",
        }

        for lvl in range(N_LEVELS):
            row[f"bid_price_{lvl + 1}"] = format_tick_price(
                bid_prices_ticks[lvl], spec.tick_size, decimals
            )
        for lvl in range(N_LEVELS):
            row[f"bid_qty_{lvl + 1}"] = bid_qtys[lvl]
        for lvl in range(N_LEVELS):
            row[f"ask_price_{lvl + 1}"] = format_tick_price(
                ask_prices_ticks[lvl], spec.tick_size, decimals
            )
        for lvl in range(N_LEVELS):
            row[f"ask_qty_{lvl + 1}"] = ask_qtys[lvl]

        row["mid_price"] = f"{mid_dec:.{mid_decimals}f}"
        row["spread"] = f"{spread_dec:.{decimals}f}"
        row["bid_depth_10"] = bid_depth_10
        row["ask_depth_10"] = ask_depth_10
        row["order_imbalance_10"] = round(order_imbalance_10, 6)
        row["future_mid_return_5"] = np.nan
        row["target_direction_5"] = None
        row["target_horizon_observations"] = TARGET_HORIZON

        rows.append(row)

    # Compute targets strictly within this single instrument & trading session
    mid_series = [Decimal(r["mid_price"]) for r in rows]
    for i in range(OBSERVATIONS_PER_DAY - TARGET_HORIZON):
        m_now = mid_series[i]
        m_fut = mid_series[i + TARGET_HORIZON]
        ret = float((m_fut - m_now) / m_now)
        rows[i]["future_mid_return_5"] = round(ret, 8)
        if ret > DIRECTION_THRESHOLD:
            rows[i]["target_direction_5"] = "UP"
        elif ret < -DIRECTION_THRESHOLD:
            rows[i]["target_direction_5"] = "DOWN"
        else:
            rows[i]["target_direction_5"] = "FLAT"

    closing_mid = float(mid_series[-1])
    return rows, closing_mid


def generate_dataset() -> pd.DataFrame:
    """Generate the complete 10,000-row synthetic LOB DataFrame."""
    rng = np.random.default_rng(RANDOM_SEED)
    all_rows: list[dict] = []

    for spec in INSTRUMENTS:
        next_open = spec.initial_price
        for day_idx, trading_date in enumerate(TRADING_DATES):
            if day_idx > 0:
                # Realistic small synthetic overnight price gap (~0.3% std)
                overnight_ret = rng.normal(0.0, 0.003)
                next_open = max(10.0, next_open * (1.0 + overnight_ret))
            session_rows, closing_mid = simulate_session(spec, trading_date, next_open, rng)
            all_rows.extend(session_rows)
            next_open = closing_mid

    df = pd.DataFrame(all_rows)
    return df


def build_data_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    """Create the complete column-level data dictionary CSV."""
    entries: list[dict] = [
        ("instrument_id", "string", "metadata", "Unique synthetic instrument identifier (VQ001-VQ005).", "Not nullable; primary key component."),
        ("symbol", "string", "metadata", "Fictional ticker symbol for the instrument.", "ALPHATECH, NORTHBANK, GREENENERGY, METALWORKS, URBANRETAIL."),
        ("company_name", "string", "metadata", "Fictional company name.", "Not a real public company."),
        ("exchange", "string", "metadata", "Simulated exchange venue code.", "Always VQEX (VectraQuant Simulated Exchange; fictional)."),
        ("country", "string", "metadata", "Simulated market jurisdiction label.", "Always SIMULATED; does not represent any real country."),
        ("trading_date", "date (YYYY-MM-DD)", "metadata", "Synthetic trading session date.", "5 consecutive weekdays: 2026-01-05 to 2026-01-09."),
        ("observation_index", "integer", "metadata", "Sequential 1-based snapshot counter within each instrument/day session.", "Ranges from 1 to 400 per (instrument_id, trading_date)."),
        ("timestamp", "datetime (ISO-8601)", "metadata", "Synthetic snapshot timestamp within the session.", "Starts at 09:30:00, increments by 5 seconds up to 10:03:15."),
        ("tick_size", "decimal", "metadata", "Minimum allowable price increment for the instrument.", "0.01 for VQ001/VQ002/VQ005; 0.05 for VQ003/VQ004."),
    ]

    for lvl in range(1, N_LEVELS + 1):
        entries.append((
            f"bid_price_{lvl}",
            "decimal",
            "limit_order_book",
            f"Bid limit price at book depth level {lvl} ({'best bid' if lvl == 1 else f'level {lvl} below best bid'}).",
            "Positive, aligned to tick_size, strictly decreasing from level 1 to 10.",
        ))
    for lvl in range(1, N_LEVELS + 1):
        entries.append((
            f"bid_qty_{lvl}",
            "integer",
            "limit_order_book",
            f"Aggregate resting bid quantity (shares) at depth level {lvl}.",
            "Strictly positive integer (>= 1).",
        ))
    for lvl in range(1, N_LEVELS + 1):
        entries.append((
            f"ask_price_{lvl}",
            "decimal",
            "limit_order_book",
            f"Ask limit price at book depth level {lvl} ({'best ask' if lvl == 1 else f'level {lvl} above best ask'}).",
            "Positive, aligned to tick_size, strictly increasing from level 1 to 10; ask_price_1 > bid_price_1.",
        ))
    for lvl in range(1, N_LEVELS + 1):
        entries.append((
            f"ask_qty_{lvl}",
            "integer",
            "limit_order_book",
            f"Aggregate resting ask quantity (shares) at depth level {lvl}.",
            "Strictly positive integer (>= 1).",
        ))

    entries.extend([
        ("mid_price", "decimal", "derived_feature", "Midpoint between best bid and best ask: (bid_price_1 + ask_price_1) / 2.", "Exact half-tick precision."),
        ("spread", "decimal", "derived_feature", "Quoted top-of-book bid-ask spread: ask_price_1 - bid_price_1.", "Strictly positive multiple of tick_size (>= 1 tick)."),
        ("bid_depth_10", "integer", "derived_feature", "Cumulative bid quantity across levels 1 through 10: sum(bid_qty_1..10).", "Strictly positive integer."),
        ("ask_depth_10", "integer", "derived_feature", "Cumulative ask quantity across levels 1 through 10: sum(ask_qty_1..10).", "Strictly positive integer."),
        ("order_imbalance_10", "float", "derived_feature", "Normalized 10-level order book imbalance: (bid_depth_10 - ask_depth_10) / (bid_depth_10 + ask_depth_10).", "Bounded in [-1, 1]; positive implies heavier bid-side liquidity."),
        ("future_mid_return_5", "float (nullable)", "ml_target", "Forward 5-observation mid-price return within the same instrument and trading_date: (mid_price[t+5] - mid_price[t]) / mid_price[t].", "Null for observations 396-400 of every session (125 nulls total). No cross-session leakage."),
        ("target_direction_5", "string (nullable)", "ml_target", f"3-class directional target derived from future_mid_return_5 using a +/-{DIRECTION_THRESHOLD:.5f} (2.5 bps) neutral threshold.", "UP (> +0.00025), DOWN (< -0.00025), FLAT (within band); null for final 5 rows of every session."),
        ("target_horizon_observations", "integer", "ml_target", "Forecast horizon measured in number of future observations used to compute the target.", "Constant value 5 indicating the 5-step (25-second) lookahead horizon."),
    ])

    dd_df = pd.DataFrame(
        entries,
        columns=["column_name", "data_type", "category", "description", "notes_and_constraints"],
    )
    assert list(dd_df["column_name"]) == list(df.columns), (
        "Data dictionary columns do not match dataset columns!"
    )
    return dd_df


def write_readme(output_path: Path, report_text: str) -> None:
    """Write comprehensive README.txt for the VectraQuant synthetic dataset."""
    readme = f"""================================================================================
VECTRAQUANT SYNTHETIC LIMIT ORDER BOOK (LOB) DATASET
================================================================================

1. OVERVIEW
-----------
This dataset is a 100% synthetic, internally consistent Level-2 (10-level) Limit
Order Book dataset created for the VectraQuant project to support learning and
experimentation with:
  - Financial time-series preprocessing & validation
  - Limit Order Book (LOB) feature engineering
  - Exploratory data analysis (EDA) & microstructure visualization
  - Short-term directional price-movement prediction (classification & regression)

DISCLAIMER: This is NOT real stock-market data. All instruments, tickers,
company names, exchange identifiers, timestamps, prices, and order quantities
are fictional and generated algorithmically in Python. Nothing in this dataset
comes from a real exchange or represents real-world market statistics.

2. FILES INCLUDED
-----------------
  - vectraquant_synthetic_order_book.csv : Complete 10,000-row x 57-column dataset
  - vectraquant_data_dictionary.csv      : Column names, types, formulas & constraints
  - generate_vectraquant_lob.py          : Reproducible generator & validator script
  - README.txt                           : This documentation file

3. DATASET DIMENSIONS & INSTRUMENTS
-----------------------------------
  - Instruments          : 5 fictional instruments
  - Trading days / instr : 5 consecutive synthetic weekdays (2026-01-05 to 2026-01-09)
  - Observations / day   : 400 snapshots (09:30:00 to 10:03:15, 5-second cadence)
  - Total observations   : 10,000 rows
  - Total columns        : 57 columns
  - Simulated exchange   : VQEX (country label: SIMULATED)
  - Random seed          : {RANDOM_SEED}

  Instrument List:
    VQ001 | ALPHATECH   | Alpha Technologies | Tick size: 0.01 | Start ref: 120.00
    VQ002 | NORTHBANK   | North Bank         | Tick size: 0.01 | Start ref:  65.00
    VQ003 | GREENENERGY | Green Energy       | Tick size: 0.05 | Start ref:  88.50
    VQ004 | METALWORKS  | Metal Works        | Tick size: 0.05 | Start ref:  42.25
    VQ005 | URBANRETAIL | Urban Retail       | Tick size: 0.01 | Start ref:  34.80

4. GENERATION METHODOLOGY
-------------------------
Each instrument-day session is simulated on an exact integer tick grid to avoid
floating-point drift and guarantee exact tick-size alignment:

  a) Intraday Microstructure Regime:
     - A mild U-shaped intraday multiplier raises volatility and slightly widens
       spreads near the start and end of each session while thinning liquidity.
     - Volatility clustering is introduced via a stationary AR(1) log-volatility
       process.
  b) Order-Flow Pressure & Price Evolution:
     - A persistent AR(1) latent order-flow factor biases bid vs. ask quantities
       (strongest near top-of-book, tapering smoothly across deeper levels).
     - Between consecutive snapshots, the latent fair price evolves via mild
       mean reversion toward the session open, a gentle linear push from latent
       order-flow pressure and lagged order imbalance, and stochastic noise.
     - Overnight gaps between consecutive days for the same instrument follow a
       small Gaussian return around the prior session's closing mid-price.
  c) Order Book Ladder (10 Levels):
     - Best bid and best ask sit symmetrically around the latent price with an
       integer tick spread in [1, 5], guaranteeing bid_price_1 < ask_price_1.
     - Deeper levels step monotonically by 1 tick (or occasionally 2 ticks for
       less liquid/more volatile names) so bids strictly decrease and asks
       strictly increase from level 1 to level 10.
     - Level quantities are drawn from lognormal distributions with a realistic
       depth growth profile and clamped to strictly positive integers (>= 1).
  d) Derived Financial Features:
     - mid_price          = (bid_price_1 + ask_price_1) / 2
     - spread             = ask_price_1 - bid_price_1
     - bid_depth_10       = sum(bid_qty_1 ... bid_qty_10)
     - ask_depth_10       = sum(ask_qty_1 ... ask_qty_10)
     - order_imbalance_10 = (bid_depth_10 - ask_depth_10) / (bid_depth_10 + ask_depth_10)
  e) Machine Learning Targets (Zero Leakage):
     - Computed strictly inside each (instrument_id, trading_date) session,
       sorted by observation_index.
     - target_horizon_observations = 5 (i.e., 25 seconds forward).
     - future_mid_return_5(t) = (mid_price(t + 5) - mid_price(t)) / mid_price(t)
     - target_direction_5:
         UP   if future_mid_return_5 >  +{DIRECTION_THRESHOLD:.5f} (+2.5 bps)
         DOWN if future_mid_return_5 <  -{DIRECTION_THRESHOLD:.5f} (-2.5 bps)
         FLAT if -{DIRECTION_THRESHOLD:.5f} <= future_mid_return_5 <= +{DIRECTION_THRESHOLD:.5f}
     - The final 5 observations (indices 396-400) of every instrument-day
       session have null future_mid_return_5 and target_direction_5 values.

5. COLUMN GROUPS
----------------
  - Metadata (9 cols):
      instrument_id, symbol, company_name, exchange, country, trading_date,
      observation_index, timestamp, tick_size
  - Limit Order Book (40 cols):
      bid_price_1..10, bid_qty_1..10, ask_price_1..10, ask_qty_1..10
  - Derived Features (5 cols):
      mid_price, spread, bid_depth_10, ask_depth_10, order_imbalance_10
  - ML Targets (3 cols):
      future_mid_return_5, target_direction_5, target_horizon_observations

6. ASSUMPTIONS & LIMITATIONS
----------------------------
  - Snapshot-based book only: does not model individual order IDs, cancellations,
    trade executions, hidden/iceberg liquidity, or message-level queue priority.
  - Regular 5-second intervals rather than irregular event-driven arrivals.
  - Short 33m20s simulated window per session (400 x 5s) rather than a full
    multi-hour exchange session.
  - Stationary synthetic relationships: real financial markets exhibit regime
    shifts, corporate events, news jumps, cross-asset contagion, and latency
    arbitrage that are intentionally omitted here.
  - Do NOT evaluate trading profitability or draw real-world empirical market
    conclusions from models trained on this synthetic dataset.
  - When splitting train/validation/test sets, always use chronological or
    session-based splits (e.g., Days 1-3 train, Day 4 val, Day 5 test) and drop
    the 125 rows with null target values before supervised training.

7. VALIDATION SUMMARY (FROM CSV ROUND-TRIP CHECK)
-------------------------------------------------
{report_text}
================================================================================
"""
    output_path.write_text(readme, encoding="utf-8")


def validate_csv(csv_path: Path) -> str:
    """Reload saved CSV and verify every structural, numeric, and leakage rule."""
    # Read strings for exact Decimal price/tick verification
    raw_df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    df = pd.read_csv(csv_path)

    errors: list[str] = []

    # 1. Exact dimensions
    expected_rows = len(INSTRUMENTS) * len(TRADING_DATES) * OBSERVATIONS_PER_DAY
    expected_cols = 9 + 4 * N_LEVELS + 5 + 3
    if df.shape != (expected_rows, expected_cols):
        errors.append(f"Shape mismatch: got {df.shape}, expected ({expected_rows}, {expected_cols})")

    # 2. Exactly 5 unique instruments matching specification
    expected_inst = {
        (s.instrument_id, s.symbol, s.company_name) for s in INSTRUMENTS
    }
    actual_inst = set(
        df[["instrument_id", "symbol", "company_name"]].drop_duplicates().itertuples(index=False, name=None)
    )
    if actual_inst != expected_inst:
        errors.append(f"Instrument mismatch: {actual_inst} != {expected_inst}")

    # 3. Exactly 5 trading dates per instrument and 400 obs per session
    dates_per_inst = df.groupby("instrument_id")["trading_date"].nunique()
    if not (dates_per_inst == 5).all():
        errors.append(f"Dates per instrument invalid:\n{dates_per_inst}")

    obs_per_session = df.groupby(["instrument_id", "trading_date"]).size()
    if not (obs_per_session == OBSERVATIONS_PER_DAY).all():
        errors.append("Not all (instrument_id, trading_date) sessions have 400 rows.")

    # 4. No duplicates
    dup_key = df.duplicated(subset=["instrument_id", "trading_date", "observation_index"]).sum()
    dup_ts = df.duplicated(subset=["instrument_id", "timestamp"]).sum()
    if dup_key > 0 or dup_ts > 0:
        errors.append(f"Duplicates found: key={dup_key}, timestamp={dup_ts}")

    # 5. Missing values check
    non_target_cols = [
        c for c in df.columns if c not in {"future_mid_return_5", "target_direction_5"}
    ]
    non_target_nulls = int(df[non_target_cols].isna().sum().sum())
    if non_target_nulls > 0:
        errors.append(f"Unexpected missing values in non-target columns: {non_target_nulls}")

    # 6. Quantities strictly positive integers
    qty_cols = [f"bid_qty_{i}" for i in range(1, N_LEVELS + 1)] + [
        f"ask_qty_{i}" for i in range(1, N_LEVELS + 1)
    ]
    for col in qty_cols:
        if not pd.api.types.is_integer_dtype(df[col]):
            errors.append(f"Quantity column {col} is not integer dtype: {df[col].dtype}")
        if (df[col] <= 0).any():
            errors.append(f"Non-positive quantity found in {col}")

    # 7. Price ordering, positivity, tick alignment (exact Decimal check)
    bid_price_cols = [f"bid_price_{i}" for i in range(1, N_LEVELS + 1)]
    ask_price_cols = [f"ask_price_{i}" for i in range(1, N_LEVELS + 1)]

    for i in range(N_LEVELS - 1):
        if not (df[bid_price_cols[i]] > df[bid_price_cols[i + 1]]).all():
            errors.append(f"Bid ordering violated between level {i+1} and {i+2}")
        if not (df[ask_price_cols[i]] < df[ask_price_cols[i + 1]]).all():
            errors.append(f"Ask ordering violated between level {i+1} and {i+2}")

    if not (df["bid_price_1"] < df["ask_price_1"]).all():
        errors.append("Best bid is not strictly less than best ask on some row(s)")

    if (df[bid_price_cols + ask_price_cols] <= 0).any().any():
        errors.append("Non-positive price detected")

    # Exact Decimal tick-size alignment & exact mid_price/spread checks
    for row_idx, r in raw_df.iterrows():
        tick = Decimal(r["tick_size"])
        for col in bid_price_cols + ask_price_cols:
            p = Decimal(r[col])
            if (p % tick) != 0:
                errors.append(f"Tick misalignment at row {row_idx}, {col}={p}, tick={tick}")
                break
        if errors:
            break

        best_bid = Decimal(r["bid_price_1"])
        best_ask = Decimal(r["ask_price_1"])
        expected_mid = (best_bid + best_ask) / Decimal(2)
        expected_spread = best_ask - best_bid
        if Decimal(r["mid_price"]) != expected_mid:
            errors.append(f"mid_price mismatch at row {row_idx}")
            break
        if Decimal(r["spread"]) != expected_spread:
            errors.append(f"spread mismatch at row {row_idx}")
            break

    # 8. Derived depth & imbalance exact verification
    calc_bid_depth = df[[f"bid_qty_{i}" for i in range(1, N_LEVELS + 1)]].sum(axis=1)
    calc_ask_depth = df[[f"ask_qty_{i}" for i in range(1, N_LEVELS + 1)]].sum(axis=1)
    calc_imb_unrounded = (calc_bid_depth - calc_ask_depth) / (calc_bid_depth + calc_ask_depth)

    if not (df["bid_depth_10"] == calc_bid_depth).all():
        errors.append("bid_depth_10 mismatch")
    if not (df["ask_depth_10"] == calc_ask_depth).all():
        errors.append("ask_depth_10 mismatch")
    max_imb_err = float(np.abs(df["order_imbalance_10"] - calc_imb_unrounded).max())
    if max_imb_err > 5.000001e-7:
        errors.append(f"order_imbalance_10 rounding error too large: {max_imb_err:.2e}")

    # 9. Target calculation & leakage checks
    df_sorted = df.sort_values(["instrument_id", "trading_date", "observation_index"]).reset_index(drop=True)
    grouped_future_mid = df_sorted.groupby(["instrument_id", "trading_date"])["mid_price"].shift(-TARGET_HORIZON)
    calc_ret = ((grouped_future_mid - df_sorted["mid_price"]) / df_sorted["mid_price"]).round(8)

    expected_null_mask = df_sorted["observation_index"] > (OBSERVATIONS_PER_DAY - TARGET_HORIZON)
    expected_null_count = int(expected_null_mask.sum())

    if expected_null_count != len(INSTRUMENTS) * len(TRADING_DATES) * TARGET_HORIZON:
        errors.append(f"Unexpected expected null count: {expected_null_count}")

    if not (df_sorted["future_mid_return_5"].isna() == expected_null_mask).all():
        errors.append("future_mid_return_5 null mask mismatch (possible target leakage!)")
    if not (df_sorted["target_direction_5"].isna() == expected_null_mask).all():
        errors.append("target_direction_5 null mask mismatch (possible target leakage!)")

    valid_mask = ~expected_null_mask
    max_ret_diff = float(
        np.abs(df_sorted.loc[valid_mask, "future_mid_return_5"] - calc_ret.loc[valid_mask]).max()
    )
    if max_ret_diff > 1e-8:
        errors.append(f"future_mid_return_5 max error too large: {max_ret_diff}")

    expected_dir = np.where(
        calc_ret > DIRECTION_THRESHOLD,
        "UP",
        np.where(calc_ret < -DIRECTION_THRESHOLD, "DOWN", "FLAT"),
    )
    actual_dir = df_sorted.loc[valid_mask, "target_direction_5"].to_numpy()
    if not np.array_equal(actual_dir, expected_dir[valid_mask]):
        errors.append("target_direction_5 classification mismatch")

    if not (df_sorted["target_horizon_observations"] == TARGET_HORIZON).all():
        errors.append("target_horizon_observations not consistently equal to 5")

    # Sanity check: signal strength (correlation between OBI and future return)
    valid_df = df_sorted.loc[valid_mask]
    obi_corr = float(valid_df["order_imbalance_10"].corr(valid_df["future_mid_return_5"]))

    # Target distribution
    dir_counts = df_sorted["target_direction_5"].value_counts(dropna=False)
    null_ret = int(df_sorted["future_mid_return_5"].isna().sum())
    null_dir = int(df_sorted["target_direction_5"].isna().sum())

    if errors:
        raise ValueError("VALIDATION FAILED:\n- " + "\n- ".join(errors))

    lines = [
        f"Status                  : ALL CHECKS PASSED",
        f"Shape                   : {df.shape[0]:,} rows x {df.shape[1]} columns",
        f"Unique instruments      : {df['instrument_id'].nunique()} ({', '.join(sorted(df['symbol'].unique()))})",
        f"Trading dates           : {df['trading_date'].nunique()} ({', '.join(sorted(df['trading_date'].unique()))})",
        f"Obs per instr/day       : {OBSERVATIONS_PER_DAY} (5-second snapshots, 09:30:00 to 10:03:15)",
        f"Duplicates (key / ts)   : {dup_key} / {dup_ts}",
        f"Non-target missing vals : {non_target_nulls}",
        f"Target missing vals     : future_mid_return_5={null_ret}, target_direction_5={null_dir} (last 5 rows x 25 sessions)",
        f"Max target calc error   : {max_ret_diff:.2e}",
        f"OBI-to-return corr      : {obi_corr:+.4f} (confirming non-trivial synthetic signal)",
        f"Neutral threshold       : +/-{DIRECTION_THRESHOLD:.5f} (2.5 bps)",
        f"Target direction counts :",
    ]
    for label in ["UP", "FLAT", "DOWN"]:
        cnt = int(dir_counts.get(label, 0))
        pct_valid = 100.0 * cnt / valid_mask.sum()
        pct_total = 100.0 * cnt / len(df_sorted)
        lines.append(f"    {label:<5} : {cnt:5,} ({pct_valid:5.2f}% of labeled, {pct_total:5.2f}% of total)")
    cnt_null = int(df_sorted["target_direction_5"].isna().sum())
    lines.append(f"    NULL  : {cnt_null:5,} ({100.0 * cnt_null / len(df_sorted):5.2f}% of total)")

    lines.append("Instrument summary (mid_price & spread stats):")
    for spec in INSTRUMENTS:
        sub = df[df["instrument_id"] == spec.instrument_id]
        lines.append(
            f"    {spec.instrument_id} ({spec.symbol:<11}) | tick={spec.tick_size} "
            f"| mid=[{sub['mid_price'].min():.3f}, {sub['mid_price'].max():.3f}] "
            f"| avg_spread={sub['spread'].mean():.4f} "
            f"| avg_obi={sub['order_imbalance_10'].mean():+.4f}"
        )

    return "\n".join(lines)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_dataset()
    dataset_path = OUTPUT_DIR / "vectraquant_synthetic_order_book.csv"
    df.to_csv(dataset_path, index=False, quoting=csv.QUOTE_MINIMAL)

    dd_df = build_data_dictionary(df)
    dd_path = OUTPUT_DIR / "vectraquant_data_dictionary.csv"
    dd_df.to_csv(dd_path, index=False, quoting=csv.QUOTE_MINIMAL)

    report = validate_csv(dataset_path)

    readme_path = OUTPUT_DIR / "README.txt"
    write_readme(readme_path, report)

    print("=== VECTRAQUANT VALIDATION REPORT ===")
    print(report)
    print("\nGenerated files:")
    for p in [dataset_path, dd_path, readme_path]:
        print(f"  - {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

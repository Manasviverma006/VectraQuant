Live Demo: https://vectraquant.streamlit.app/


================================================================================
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
  - Random seed          : 42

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
         UP   if future_mid_return_5 >  +0.00025 (+2.5 bps)
         DOWN if future_mid_return_5 <  -0.00025 (-2.5 bps)
         FLAT if -0.00025 <= future_mid_return_5 <= +0.00025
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
Status                  : ALL CHECKS PASSED
Shape                   : 10,000 rows x 57 columns
Unique instruments      : 5 (ALPHATECH, GREENENERGY, METALWORKS, NORTHBANK, URBANRETAIL)
Trading dates           : 5 (2026-01-05, 2026-01-06, 2026-01-07, 2026-01-08, 2026-01-09)
Obs per instr/day       : 400 (5-second snapshots, 09:30:00 to 10:03:15)
Duplicates (key / ts)   : 0 / 0
Non-target missing vals : 0
Target missing vals     : future_mid_return_5=125, target_direction_5=125 (last 5 rows x 25 sessions)
Max target calc error   : 1.00e-08
OBI-to-return corr      : +0.1031 (confirming non-trivial synthetic signal)
Neutral threshold       : +/-0.00025 (2.5 bps)
Target direction counts :
    UP    : 3,688 (37.35% of labeled, 36.88% of total)
    FLAT  : 2,601 (26.34% of labeled, 26.01% of total)
    DOWN  : 3,586 (36.31% of labeled, 35.86% of total)
    NULL  :   125 ( 1.25% of total)
Instrument summary (mid_price & spread stats):
    VQ001 (ALPHATECH  ) | tick=0.01 | mid=[119.150, 120.500] | avg_spread=0.0188 | avg_obi=+0.0068
    VQ002 (NORTHBANK  ) | tick=0.01 | mid=[64.700, 65.330] | avg_spread=0.0156 | avg_obi=-0.0074
    VQ003 (GREENENERGY) | tick=0.05 | mid=[88.050, 90.225] | avg_spread=0.1038 | avg_obi=+0.0076
    VQ004 (METALWORKS ) | tick=0.05 | mid=[40.850, 43.150] | avg_spread=0.0881 | avg_obi=+0.0003
    VQ005 (URBANRETAIL) | tick=0.01 | mid=[34.605, 35.160] | avg_spread=0.0166 | avg_obi=+0.0000
================================================================================

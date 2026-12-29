
import pandas as pd
import numpy as np

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/vectraquant_synthetic_order_book.csv")

print("\n========== VECTRAQUANT DATA VALIDATION ==========\n")


# ==========================================
# 2. BASIC DATASET INFORMATION
# ==========================================

print("1. Dataset dimensions:", df.shape)

print("\n2. Unique instruments:", df["instrument_id"].nunique())

print("\n3. Observations per instrument per day:")

print(
    df.groupby(["instrument_id", "trading_date"])
      .size()
)


# ==========================================
# 3. DUPLICATE OBSERVATION CHECK
# ==========================================

duplicates = df.duplicated(
    subset=["instrument_id", "trading_date", "observation_index"]
).sum()

print("\n4. Duplicate observations:", duplicates)


# ==========================================
# 4. ORDER BOOK PRICE VALIDATION
# ==========================================

# Bid prices must decrease from level 1 to level 10

bid_valid = all(
    (df[f"bid_price_{i}"] > df[f"bid_price_{i+1}"]).all()
    for i in range(1, 10)
)

print("\n5. Bid prices correctly ordered:", bid_valid)


# Ask prices must increase from level 1 to level 10

ask_valid = all(
    (df[f"ask_price_{i}"] < df[f"ask_price_{i+1}"]).all()
    for i in range(1, 10)
)

print("6. Ask prices correctly ordered:", ask_valid)


# Best bid must be lower than best ask

spread_valid = (
    df["bid_price_1"] < df["ask_price_1"]
).all()

print("7. Best bid below best ask:", spread_valid)


# ==========================================
# 5. QUANTITY VALIDATION
# ==========================================

quantity_valid = all(
    (df[f"{side}_qty_{i}"] > 0).all()
    for side in ["bid", "ask"]
    for i in range(1, 11)
)

print("8. All quantities positive:", quantity_valid)


# ==========================================
# 6. MID-PRICE VALIDATION
# ==========================================

expected_mid = (
    df["bid_price_1"] + df["ask_price_1"]
) / 2

mid_valid = np.allclose(
    df["mid_price"],
    expected_mid,
    atol=1e-8
)

print("9. Mid-price calculation correct:", mid_valid)


# ==========================================
# 7. SPREAD VALIDATION
# ==========================================

expected_spread = (
    df["ask_price_1"] - df["bid_price_1"]
)

spread_calc_valid = np.allclose(
    df["spread"],
    expected_spread,
    atol=1e-8
)

print("10. Spread calculation correct:", spread_calc_valid)


# ==========================================
# 8. SORT DATA CHRONOLOGICALLY
# ==========================================

df = df.sort_values(
    ["instrument_id", "trading_date", "observation_index"]
).reset_index(drop=True)


# ==========================================
# 9. MISSING TARGET VALIDATION
# ==========================================

null_counts = df.groupby(
    ["instrument_id", "trading_date"]
)["target_direction_5"].apply(
    lambda x: x.isna().sum()
)

print("\n11. Missing targets per session:")
print(null_counts)

missing_valid = (null_counts == 5).all()

print(
    "\n12. Exactly five missing targets per session:",
    missing_valid
)


# ==========================================
# 10. FUTURE RETURN VALIDATION
# ==========================================

future_mid = df.groupby(
    ["instrument_id", "trading_date"]
)["mid_price"].shift(-5)

expected_return = (
    future_mid - df["mid_price"]
) / df["mid_price"]

valid_targets = df["future_mid_return_5"].notna()

target_return_valid = np.allclose(
    df.loc[valid_targets, "future_mid_return_5"],
    expected_return.loc[valid_targets],
    atol=1e-7
)

print(
    "\n13. Future return calculation correct:",
    target_return_valid
)


# ==========================================
# 11. BID DEPTH VALIDATION
# ==========================================

expected_bid_depth = sum(
    df[f"bid_qty_{i}"] for i in range(1, 11)
)

bid_depth_valid = (
    df["bid_depth_10"] == expected_bid_depth
).all()

print("\n14. Bid depth correct:", bid_depth_valid)


# ==========================================
# 12. ASK DEPTH VALIDATION
# ==========================================

expected_ask_depth = sum(
    df[f"ask_qty_{i}"] for i in range(1, 11)
)

ask_depth_valid = (
    df["ask_depth_10"] == expected_ask_depth
).all()

print("15. Ask depth correct:", ask_depth_valid)


# ==========================================
# 13. ORDER IMBALANCE VALIDATION
# ==========================================

expected_imbalance = (
    (expected_bid_depth - expected_ask_depth) /
    (expected_bid_depth + expected_ask_depth)
)

imbalance_valid = np.allclose(
    df["order_imbalance_10"],
    expected_imbalance,
    atol=1e-5
)

print("16. Order imbalance correct:", imbalance_valid)


# ==========================================
# 14. TARGET DIRECTION DIAGNOSIS
# ==========================================

threshold = 0.00025
expected_direction = pd.Series(
    index=df.index,
    dtype="object"
)

expected_direction.loc[
    expected_return > threshold
] = "UP"

expected_direction.loc[
    expected_return < -threshold
] = "DOWN"

expected_direction.loc[
    expected_return.notna() &
    (expected_return >= -threshold) &
    (expected_return <= threshold)
] = "FLAT"


actual_direction = (
    df["target_direction_5"].fillna("MISSING")
)

expected_direction = (
    expected_direction.fillna("MISSING")
)

mismatch = actual_direction != expected_direction

direction_valid = not mismatch.any()

print("\n17. Target direction correct:", direction_valid)

print("Number of mismatches:", mismatch.sum())

if mismatch.any():

    print("\nMismatch breakdown:")

    print(
        pd.crosstab(
            actual_direction[mismatch],
            expected_direction[mismatch],
            rownames=["Generated label"],
            colnames=["Expected label"]
        )
    )

    print("\nFirst 10 mismatched observations:")

    print(
        df.loc[
            mismatch,
            [
                "instrument_id",
                "trading_date",
                "observation_index",
                "mid_price",
                "future_mid_return_5",
                "target_direction_5"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nExpected labels for those observations:")

    print(
        expected_direction[mismatch].head(10).to_string()
    )


# ==========================================
# 15. TICK SIZE VALIDATION
# ==========================================

price_columns = [
    f"{side}_price_{level}"
    for side in ["bid", "ask"]
    for level in range(1, 11)
]

tick_valid = all(
    np.allclose(
        df[column] / df["tick_size"],
        np.round(df[column] / df["tick_size"]),
        atol=1e-7
    )
    for column in price_columns
)

print("\n18. Prices aligned with tick size:", tick_valid)


# ==========================================
# 16. TIMESTAMP VALIDATION
# ==========================================

timestamp_df = df.copy()

timestamp_df["timestamp"] = pd.to_datetime(
    timestamp_df["timestamp"]
)

time_valid = timestamp_df.groupby(
    ["instrument_id", "trading_date"]
)["timestamp"].apply(
    lambda x: x.is_monotonic_increasing
).all()

print("19. Timestamps correctly ordered:", time_valid)


# ==========================================
# 17. FINAL VALIDATION SUMMARY
# ==========================================

checks = {
    "Dataset dimensions": df.shape == (10000, 57),
    "Unique instruments": df["instrument_id"].nunique() == 5,
    "Duplicate observations": duplicates == 0,
    "Bid price ordering": bid_valid,
    "Ask price ordering": ask_valid,
    "Best bid below best ask": spread_valid,
    "Positive quantities": quantity_valid,
    "Mid-price": mid_valid,
    "Spread": spread_calc_valid,
    "Missing targets": missing_valid,
    "Future returns": target_return_valid,
    "Bid depth": bid_depth_valid,
    "Ask depth": ask_depth_valid,
    "Order imbalance": imbalance_valid,
    "Target direction": direction_valid,
    "Tick size": tick_valid,
    "Timestamp ordering": time_valid
}

passed = sum(checks.values())
total = len(checks)

print("\n========== FINAL VALIDATION SUMMARY ==========\n")

for check, result in checks.items():
    status = "PASS" if result else "FAIL"
    print(f"{check}: {status}")

print(f"\nTotal checks passed: {passed}/{total}")

if passed == total:
    print("\nAll implemented validation checks passed.")
else:
    print("\nSome checks failed. Investigate before proceeding.")

print("\n========== END ==========")

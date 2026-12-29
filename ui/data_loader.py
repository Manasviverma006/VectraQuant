"""Cached data, model, and evaluation loaders for VectraQuant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

CLASS_LABELS = ["DOWN", "FLAT", "UP"]


@st.cache_data(show_spinner=False)
def load_engineered_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "vectraquant_engineered.csv")
    if "timestamp" in df.columns:
        df["timestamp_dt"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["time_label"] = df["timestamp_dt"].dt.strftime("%H:%M:%S").fillna(df["timestamp"].astype(str))
    if "spread" in df.columns and "mid_price" in df.columns:
        df["spread_bps"] = np.where(df["mid_price"] > 0, (df["spread"] / df["mid_price"]) * 10_000, np.nan)
    return df


@st.cache_data(show_spinner=False)
def load_data_dictionary() -> pd.DataFrame | None:
    path = DATA_DIR / "vectraquant_data_dictionary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_backtest_trades() -> pd.DataFrame | None:
    path = DATA_DIR / "backtest_trades.csv"
    if not path.exists():
        return None
    bt = pd.read_csv(path)
    if "timestamp" in bt.columns:
        bt["timestamp_dt"] = pd.to_datetime(bt["timestamp"], errors="coerce")
    bt["step"] = np.arange(1, len(bt) + 1)
    return bt


@st.cache_resource(show_spinner=False)
def load_ml_artifacts() -> dict[str, Any] | None:
    required = [
        MODELS_DIR / "feature_columns.pkl",
        MODELS_DIR / "feature_scaler.pkl",
        MODELS_DIR / "logistic_regression.pkl",
        MODELS_DIR / "random_forest.pkl",
        DATA_DIR / "X_test.csv",
        DATA_DIR / "y_test.csv",
    ]
    if not all(p.exists() for p in required):
        return None

    feature_columns = list(joblib.load(MODELS_DIR / "feature_columns.pkl"))
    scaler = joblib.load(MODELS_DIR / "feature_scaler.pkl")
    lr_model = joblib.load(MODELS_DIR / "logistic_regression.pkl")
    rf_model = joblib.load(MODELS_DIR / "random_forest.pkl")

    X_test = pd.read_csv(DATA_DIR / "X_test.csv")[feature_columns]
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0].astype(int)

    meta_path = DATA_DIR / "test_metadata.csv"
    test_meta = pd.read_csv(meta_path) if meta_path.exists() else None

    # feature_importance.csv is saved via joblib in this repo; handle both formats safely.
    fi_path = MODELS_DIR / "feature_importance.csv"
    feature_importance: pd.DataFrame
    if fi_path.exists():
        try:
            fi_obj = joblib.load(fi_path)
            feature_importance = fi_obj if isinstance(fi_obj, pd.DataFrame) else pd.DataFrame(fi_obj)
        except Exception:
            try:
                feature_importance = pd.read_csv(fi_path)
            except Exception:
                feature_importance = pd.DataFrame(
                    {"Feature": feature_columns, "Importance": rf_model.feature_importances_}
                )
    else:
        feature_importance = pd.DataFrame(
            {"Feature": feature_columns, "Importance": rf_model.feature_importances_}
        )
    feature_importance = feature_importance.sort_values("Importance", ascending=False).reset_index(drop=True)

    return {
        "feature_columns": feature_columns,
        "scaler": scaler,
        "lr_model": lr_model,
        "rf_model": rf_model,
        "X_test": X_test,
        "y_test": y_test,
        "test_meta": test_meta,
        "feature_importance": feature_importance,
    }


@st.cache_data(show_spinner=False)
def evaluate_models() -> dict[str, Any] | None:
    """Run held-out test set evaluation for Logistic Regression and Random Forest."""
    art = load_ml_artifacts()
    if art is None:
        return None

    feature_columns = art["feature_columns"]
    X_test = art["X_test"]
    y_test = art["y_test"]
    scaler = art["scaler"]
    lr = art["lr_model"]
    rf = art["rf_model"]

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_columns,
        index=X_test.index,
    )

    majority_count = int(y_test.value_counts().max())
    baseline_acc = majority_count / len(y_test)

    results: dict[str, Any] = {
        "baseline_acc": baseline_acc,
        "majority_class": CLASS_LABELS[int(y_test.value_counts().idxmax())],
        "n_test": int(len(y_test)),
        "class_dist": y_test.value_counts().sort_index().to_dict(),
        "models": {},
    }

    for name, model, features in [
        ("Logistic Regression", lr, X_test_scaled),
        ("Random Forest", rf, X_test),
    ]:
        preds = model.predict(features).astype(int)
        proba = model.predict_proba(features)
        report = classification_report(
            y_test,
            preds,
            labels=[0, 1, 2],
            target_names=CLASS_LABELS,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, preds, labels=[0, 1, 2])
        results["models"][name] = {
            "accuracy": float(accuracy_score(y_test, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, preds)),
            "f1_macro": float(f1_score(y_test, preds, average="macro")),
            "f1_weighted": float(f1_score(y_test, preds, average="weighted")),
            "report": report,
            "cm": cm,
            "preds": preds,
            "proba": proba,
            "max_conf": np.max(proba, axis=1),
        }

    # LR mean absolute coefficient magnitude across classes for comparison
    lr_coef = pd.DataFrame(
        {
            "Feature": feature_columns,
            "Mean |Coef|": np.mean(np.abs(lr.coef_), axis=0),
            "DOWN": lr.coef_[0],
            "FLAT": lr.coef_[1],
            "UP": lr.coef_[2],
        }
    ).sort_values("Mean |Coef|", ascending=False).reset_index(drop=True)
    results["lr_coef"] = lr_coef
    results["feature_importance"] = art["feature_importance"]
    return results

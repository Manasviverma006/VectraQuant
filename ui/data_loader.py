"""Cached data, model, and evaluation loaders for VectraQuant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.preprocessing import StandardScaler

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


def _safe_joblib_load(path: Path) -> Any | None:
    """Attempt to load a joblib/pickle artifact, returning None on cross-version failure."""
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_ml_artifacts() -> dict[str, Any] | None:
    x_test_path = DATA_DIR / "X_test.csv"
    y_test_path = DATA_DIR / "y_test.csv"
    if not x_test_path.exists() or not y_test_path.exists():
        return None

    x_test_raw = pd.read_csv(x_test_path)
    y_test = pd.read_csv(y_test_path).iloc[:, 0].astype(int)

    loaded_cols = _safe_joblib_load(MODELS_DIR / "feature_columns.pkl")
    if isinstance(loaded_cols, (list, tuple)) and all(c in x_test_raw.columns for c in loaded_cols):
        feature_columns = list(loaded_cols)
    else:
        feature_columns = list(x_test_raw.columns)

    X_test = x_test_raw[feature_columns]

    scaler = _safe_joblib_load(MODELS_DIR / "feature_scaler.pkl")
    lr_model = _safe_joblib_load(MODELS_DIR / "logistic_regression.pkl")
    rf_model = _safe_joblib_load(MODELS_DIR / "random_forest.pkl")
    refit_used = False

    # Cross-version sklearn/Python pickle mismatches (e.g., Tree.__cinit__ TypeError)
    # are handled gracefully by refitting from the committed training split.
    x_train_path = DATA_DIR / "X_train.csv"
    y_train_path = DATA_DIR / "y_train.csv"
    if (scaler is None or lr_model is None or rf_model is None) and (
        x_train_path.exists() and y_train_path.exists()
    ):
        X_train = pd.read_csv(x_train_path)[feature_columns]
        y_train = pd.read_csv(y_train_path).iloc[:, 0].astype(int)

        if scaler is None:
            scaler = StandardScaler().fit(X_train)
            refit_used = True
        if lr_model is None:
            X_train_scaled = pd.DataFrame(
                scaler.transform(X_train),
                columns=feature_columns,
                index=X_train.index,
            )
            lr_model = LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            ).fit(X_train_scaled, y_train)
            refit_used = True
        if rf_model is None:
            rf_model = RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ).fit(X_train, y_train)
            refit_used = True

    if scaler is None or lr_model is None or rf_model is None:
        return None

    meta_path = DATA_DIR / "test_metadata.csv"
    test_meta = pd.read_csv(meta_path) if meta_path.exists() else None

    # feature_importance.csv is saved via joblib in this repo; handle joblib, CSV, or fallback.
    fi_path = MODELS_DIR / "feature_importance.csv"
    feature_importance: pd.DataFrame
    fi_obj = _safe_joblib_load(fi_path)
    if isinstance(fi_obj, pd.DataFrame):
        feature_importance = fi_obj
    elif fi_obj is not None:
        feature_importance = pd.DataFrame(fi_obj)
    elif fi_path.exists():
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
        "refit_used": refit_used,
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

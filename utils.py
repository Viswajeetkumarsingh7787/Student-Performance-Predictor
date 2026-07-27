"""
utils.py
--------
Shared constants and preprocessing helpers used by both the training
pipeline (train.py) and the inference pipeline (predict.py).

Keeping this logic in one place guarantees that training-time and
prediction-time preprocessing can never drift apart, which is the
single most common cause of "it worked in the notebook but not in
the app" bugs.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Paths (all relative to this file, so the app works regardless of the
# directory it is launched from -- required for Streamlit Cloud).
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "StudentsPerformance.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
ENCODER_COLUMNS_PATH = ARTIFACTS_DIR / "encoded_columns.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.pkl"
FEATURE_META_PATH = ARTIFACTS_DIR / "feature_meta.pkl"

# --------------------------------------------------------------------------
# Domain constants (mirrors the original notebook's EDA/feature engineering)
# --------------------------------------------------------------------------
TARGET_COLUMN = "math_score"

# Raw numeric inputs the user actually knows about a *new* student.
NUMERIC_INPUT_COLUMNS = ["reading_score", "writing_score"]

# Raw categorical inputs collected from the user.
CATEGORICAL_INPUT_COLUMNS = [
    "gender",
    "race_ethnicity",
    "parental_level_of_education",
    "lunch",
    "test_preparation_course",
]

COLLEGE_EDUCATION_LEVELS = [
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]

# NOTE ON DATA LEAKAGE (deliberate deviation from the raw notebook):
# The original notebook engineers `average_score = (math + reading +
# writing) / 3` and then feeds that into the model used to predict
# `math_score`. Because `average_score` is mathematically derived from
# the target itself, it leaks the answer to the model (and is unknown
# for a brand-new student at prediction time anyway). A production
# model cannot use a feature it can't compute for new data, so this
# app intentionally excludes `average_score` from the model's feature
# set. Every other step of the notebook's pipeline (cleaning, text
# standardization, `test_prep_completed`, `parent_edu_level`, one-hot
# encoding, train/test split, LinearRegression, metrics) is preserved
# exactly.


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case column names and replace separators with underscores,
    exactly as done in the source notebook."""
    df = df.copy()
    df.columns = (
        df.columns.str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("/", "_", regex=False)
        .str.replace("-", "_", regex=False)
        .str.replace("__", "_", regex=False)
    )
    return df


def standardize_text_values(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case and strip whitespace for every categorical column."""
    df = df.copy()
    categorical_cols = df.select_dtypes(include="object").columns
    for col in categorical_cols:
        df[col] = df[col].astype(str).str.lower().str.strip()
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived features from the notebook (excluding the leaky
    `average_score` feature -- see NOTE ON DATA LEAKAGE above)."""
    df = df.copy()

    df["test_prep_completed"] = np.where(
        df["test_preparation_course"] == "completed", 1, 0
    )

    df["parent_edu_level"] = np.where(
        df["parental_level_of_education"].isin(COLLEGE_EDUCATION_LEVELS),
        "college",
        "school",
    )

    return df


def clean_raw_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Full cleaning pipeline applied right after loading the CSV:
    duplicate removal, column renaming, text standardization, and
    numeric-range sanity checks -- mirrors the notebook's EDA cell."""
    df = df.drop_duplicates()
    df = standardize_column_names(df)
    df = standardize_text_values(df)

    # Safety: clip any out-of-range scores into [0, 100] instead of
    # silently trusting the source file (defensive, production-grade
    # behaviour not present in the notebook but required for robustness).
    for col in ["math_score", "reading_score", "writing_score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].clip(lower=0, upper=100)

    df = df.dropna(subset=["math_score", "reading_score", "writing_score"])
    return df


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering + one-hot encoding to a cleaned
    dataframe and return the model-ready feature matrix (target
    column, if present, is left untouched -- caller drops it)."""
    df = engineer_features(df)

    encode_columns = [
        "gender",
        "race_ethnicity",
        "parental_level_of_education",
        "lunch",
        "test_preparation_course",
        "parent_edu_level",
    ]
    df_encoded = pd.get_dummies(df, columns=encode_columns, drop_first=True)
    return df_encoded


def align_to_training_columns(
    df_encoded: pd.DataFrame, training_columns: list[str]
) -> pd.DataFrame:
    """Reindex a one-hot-encoded dataframe onto the exact column set
    (and order) seen during training, filling any missing dummy
    columns with 0. This is what makes inference-time encoding exactly
    consistent with training-time encoding."""
    return df_encoded.reindex(columns=training_columns, fill_value=0)


def get_raw_category_options(df: pd.DataFrame) -> dict:
    """Return the distinct, cleaned category values for each
    categorical input column, used to populate Streamlit selectboxes."""
    options = {}
    for col in CATEGORICAL_INPUT_COLUMNS:
        options[col] = sorted(df[col].dropna().unique().tolist())
    return options

"""
predict.py
----------
Inference-only module. Loads the persisted model + preprocessing
artifacts (never retrains) and exposes `predict_math_score()` for a
single new student record collected from the Streamlit form.
"""

from __future__ import annotations

import pickle

import pandas as pd

from utils import (
    CATEGORICAL_INPUT_COLUMNS,
    ENCODER_COLUMNS_PATH,
    FEATURE_META_PATH,
    METRICS_PATH,
    MODEL_PATH,
    align_to_training_columns,
    build_feature_frame,
)


class ArtifactsNotFoundError(RuntimeError):
    """Raised when prediction is attempted before training artifacts exist."""


def _load_pickle(path):
    if not path.exists():
        raise ArtifactsNotFoundError(
            f"Missing artifact: {path.name}. Run train.py (or let the app "
            "auto-train on first launch) before requesting predictions."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def load_artifacts() -> dict:
    """Load model + supporting artifacts from disk."""
    return {
        "model": _load_pickle(MODEL_PATH),
        "training_columns": _load_pickle(ENCODER_COLUMNS_PATH),
        "metrics": _load_pickle(METRICS_PATH),
        "feature_meta": _load_pickle(FEATURE_META_PATH),
    }


def validate_input(raw_input: dict, feature_meta: dict) -> list[str]:
    """Return a list of human-readable validation error messages
    (empty list means the input is valid)."""
    errors = []

    for col in CATEGORICAL_INPUT_COLUMNS:
        value = raw_input.get(col)
        if value is None or str(value).strip() == "":
            errors.append(f"'{col.replace('_', ' ').title()}' is required.")

    for col, (low, high) in feature_meta["numeric_ranges"].items():
        value = raw_input.get(col)
        if value is None:
            errors.append(f"'{col.replace('_', ' ').title()}' is required.")
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            errors.append(f"'{col.replace('_', ' ').title()}' must be a number.")
            continue
        if not (0 <= value <= 100):
            errors.append(
                f"'{col.replace('_', ' ').title()}' must be between 0 and 100."
            )

    return errors


def predict_math_score(raw_input: dict) -> dict:
    """
    Run a single prediction.

    raw_input keys expected:
        gender, race_ethnicity, parental_level_of_education, lunch,
        test_preparation_course, reading_score, writing_score

    Returns a dict with the prediction and any validation errors.
    """
    artifacts = load_artifacts()
    feature_meta = artifacts["feature_meta"]

    errors = validate_input(raw_input, feature_meta)
    if errors:
        return {"success": False, "errors": errors, "prediction": None}

    try:
        # Build a single-row dataframe using the exact same cleaning /
        # feature-engineering / encoding steps used during training.
        row = {
            "gender": str(raw_input["gender"]).lower().strip(),
            "race_ethnicity": str(raw_input["race_ethnicity"]).lower().strip(),
            "parental_level_of_education": str(
                raw_input["parental_level_of_education"]
            )
            .lower()
            .strip(),
            "lunch": str(raw_input["lunch"]).lower().strip(),
            "test_preparation_course": str(
                raw_input["test_preparation_course"]
            )
            .lower()
            .strip(),
            "reading_score": float(raw_input["reading_score"]),
            "writing_score": float(raw_input["writing_score"]),
        }
        df_row = pd.DataFrame([row])

        df_encoded = build_feature_frame(df_row)
        df_aligned = align_to_training_columns(
            df_encoded, artifacts["training_columns"]
        )

        prediction = artifacts["model"].predict(df_aligned)[0]
        # Math scores are bounded 0-100 in the real world; clip the
        # raw linear-regression output for a sane display value.
        prediction_clipped = float(max(0, min(100, prediction)))

        return {
            "success": True,
            "errors": [],
            "prediction": prediction_clipped,
            "raw_prediction": float(prediction),
        }

    except Exception as exc:  # noqa: BLE001 - surfaced as a friendly UI message
        return {
            "success": False,
            "errors": [f"Prediction failed: {exc}"],
            "prediction": None,
        }

"""
train.py
--------
Trains the Linear Regression model that predicts a student's math
score from their demographic/academic attributes, then saves every
artifact the app needs for inference:

    artifacts/model.pkl             -> fitted LinearRegression
    artifacts/encoded_columns.pkl   -> exact one-hot column order from training
    artifacts/metrics.pkl           -> R2 / MAE / RMSE on the held-out test set
    artifacts/feature_meta.pkl      -> min/max/mean stats + category options
                                        used to build the Streamlit widgets

Run directly:
    python train.py

Or import `train_and_save()` / `load_or_train()` from app.py so the
model is trained automatically the first time the app runs (and never
retrained afterwards, per the "never retrain during prediction"
requirement).
"""

from __future__ import annotations

import pickle

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from utils import (
    ARTIFACTS_DIR,
    DATA_PATH,
    ENCODER_COLUMNS_PATH,
    FEATURE_META_PATH,
    METRICS_PATH,
    MODEL_PATH,
    TARGET_COLUMN,
    build_feature_frame,
    clean_raw_dataframe,
    get_raw_category_options,
)


def load_dataset(csv_path=DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and apply the notebook's cleaning steps."""
    df = pd.read_csv(csv_path)
    df = clean_raw_dataframe(df)
    return df


def train_and_save(csv_path=DATA_PATH) -> dict:
    """Full training pipeline: load -> clean -> engineer -> encode ->
    split -> fit -> evaluate -> persist artifacts. Returns the metrics
    dict for convenience."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df_clean = load_dataset(csv_path)

    # Feature engineering + one-hot encoding (matches the notebook,
    # minus the leaky `average_score` feature -- see utils.py).
    df_encoded = build_feature_frame(df_clean)

    X = df_encoded.drop(columns=[TARGET_COLUMN])
    y = df_encoded[TARGET_COLUMN]

    training_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    metrics = {
        "r2": float(r2_score(y_test, y_pred)),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(root_mean_squared_error(y_test, y_pred)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    # Feature importances (absolute coefficient magnitude), useful for
    # the "Model Metrics" tab in the app.
    coefficients = pd.DataFrame(
        {"feature": training_columns, "coefficient": model.coef_}
    )
    coefficients["abs_coefficient"] = coefficients["coefficient"].abs()
    coefficients = coefficients.sort_values("abs_coefficient", ascending=False)
    metrics["top_coefficients"] = coefficients.head(10).to_dict("records")

    # Metadata needed to dynamically build Streamlit widgets and to
    # validate/clean user input at prediction time.
    feature_meta = {
        "numeric_ranges": {
            "reading_score": (
                int(df_clean["reading_score"].min()),
                int(df_clean["reading_score"].max()),
            ),
            "writing_score": (
                int(df_clean["writing_score"].min()),
                int(df_clean["writing_score"].max()),
            ),
        },
        "category_options": get_raw_category_options(df_clean),
        "actual_vs_predicted": {
            "y_test": y_test.tolist(),
            "y_pred": y_pred.tolist(),
        },
    }

    # Persist all artifacts.
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    with open(ENCODER_COLUMNS_PATH, "wb") as f:
        pickle.dump(training_columns, f)

    with open(METRICS_PATH, "wb") as f:
        pickle.dump(metrics, f)

    with open(FEATURE_META_PATH, "wb") as f:
        pickle.dump(feature_meta, f)

    return metrics


def artifacts_exist() -> bool:
    return (
        MODEL_PATH.exists()
        and ENCODER_COLUMNS_PATH.exists()
        and METRICS_PATH.exists()
        and FEATURE_META_PATH.exists()
    )


def load_or_train() -> dict:
    """Train once if artifacts are missing; otherwise do nothing and
    let predict.py load the existing artifacts. Never retrains if
    artifacts are already present."""
    if not artifacts_exist():
        return train_and_save()
    with open(METRICS_PATH, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    results = train_and_save()
    print("Training complete.")
    print(f"R2:   {results['r2']:.4f}")
    print(f"MAE:  {results['mae']:.4f}")
    print(f"RMSE: {results['rmse']:.4f}")

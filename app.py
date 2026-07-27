"""
app.py
------
Streamlit UI for the Student Math Score Predictor.

Run with:
    streamlit run app.py

The app:
  1. Loads (or trains once, if artifacts are missing) the model.
  2. Shows dataset overview, feature statistics, and visualizations.
  3. Provides an auto-generated prediction form.
  4. Displays the prediction result and model evaluation metrics.

All heavy operations (data loading, training, artifact loading) are
cached with Streamlit's caching decorators to keep startup fast.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from predict import ArtifactsNotFoundError, load_artifacts, predict_math_score
from train import artifacts_exist, load_dataset, train_and_save
from utils import DATA_PATH

# --------------------------------------------------------------------------
# Page configuration
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Math Score Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------------------------------
# Cached data / artifact loaders
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    """Load and clean the dataset (cached across reruns)."""
    return load_dataset(DATA_PATH)


@st.cache_resource(show_spinner=False)
def get_artifacts() -> dict:
    """Load model + supporting artifacts. Trains once if they don't
    exist yet, then never retrains again (cached as a resource so it
    only runs once per app session)."""
    if not artifacts_exist():
        train_and_save()
    return load_artifacts()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
def render_sidebar(df: pd.DataFrame) -> str:
    st.sidebar.title("🎓 Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "Dataset Overview",
            "Feature Statistics",
            "Visualizations",
            "Predict Math Score",
            "Model Metrics",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("About")
    st.sidebar.write(
        "Predicts a student's **math score** from demographic and "
        "academic attributes using a Linear Regression model trained "
        "on the Students Performance dataset."
    )
    st.sidebar.markdown(f"**Rows in dataset:** {len(df)}")

    if st.sidebar.button("🔁 Retrain model", help="Force a fresh training run and overwrite saved artifacts."):
        with st.spinner("Retraining model..."):
            train_and_save()
        get_artifacts.clear()
        st.sidebar.success("Model retrained.")
        st.rerun()

    return page


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------
def page_dataset_overview(df: pd.DataFrame):
    st.title("🎓 Student Math Score Predictor")
    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", len(df))
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Sample Data")
    st.dataframe(df.head(20), width="stretch")

    st.subheader("Column Types")
    dtype_df = pd.DataFrame(
        {"Column": df.columns, "Type": df.dtypes.astype(str).values}
    )
    st.dataframe(dtype_df, width="stretch", hide_index=True)


def page_feature_statistics(df: pd.DataFrame):
    st.header("Feature Statistics")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()

    st.subheader("Numeric Features")
    st.dataframe(df[numeric_cols].describe().T, width="stretch")

    st.subheader("Categorical Features")
    for col in categorical_cols:
        with st.expander(f"{col} — value counts"):
            counts = df[col].value_counts().rename_axis(col).reset_index(
                name="count"
            )
            st.dataframe(counts, width="stretch", hide_index=True)


def page_visualizations(df: pd.DataFrame):
    st.header("Visualizations")

    st.subheader("Score Distributions")
    score_cols = ["math_score", "reading_score", "writing_score"]
    tabs = st.tabs(score_cols)
    for tab, col in zip(tabs, score_cols):
        with tab:
            st.bar_chart(df[col].value_counts().sort_index())

    st.subheader("Average Math Score by Category")
    cat_choice = st.selectbox(
        "Group by",
        ["gender", "lunch", "test_preparation_course", "race_ethnicity"],
    )
    grouped = df.groupby(cat_choice)["math_score"].mean().sort_values(
        ascending=False
    )
    st.bar_chart(grouped)

    st.subheader("Score Correlation")
    corr = df[score_cols].corr()
    st.dataframe(corr.style.background_gradient(cmap="Blues"), width="stretch")

    st.subheader("Reading vs. Writing vs. Math (sample)")
    st.scatter_chart(df[score_cols].sample(min(300, len(df)), random_state=42))


def page_prediction_form(df: pd.DataFrame, artifacts: dict):
    st.header("Predict Math Score")
    st.write(
        "Fill in the student's details below. Fields are generated "
        "automatically from the dataset's feature types."
    )

    feature_meta = artifacts["feature_meta"]
    category_options = feature_meta["category_options"]
    numeric_ranges = feature_meta["numeric_ranges"]

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox(
                "Gender", options=category_options["gender"]
            )
            race_ethnicity = st.selectbox(
                "Race/Ethnicity", options=category_options["race_ethnicity"]
            )
            parental_level_of_education = st.selectbox(
                "Parental Level of Education",
                options=category_options["parental_level_of_education"],
            )

        with col2:
            lunch = st.selectbox("Lunch Type", options=category_options["lunch"])
            test_preparation_course = st.selectbox(
                "Test Preparation Course",
                options=category_options["test_preparation_course"],
            )

        col3, col4 = st.columns(2)
        with col3:
            r_low, r_high = numeric_ranges["reading_score"]
            reading_score = st.slider(
                "Reading Score", min_value=0, max_value=100, value=int((r_low + r_high) // 2)
            )
        with col4:
            w_low, w_high = numeric_ranges["writing_score"]
            writing_score = st.slider(
                "Writing Score", min_value=0, max_value=100, value=int((w_low + w_high) // 2)
            )

        submitted = st.form_submit_button("Predict Math Score", type="primary")

    if submitted:
        raw_input = {
            "gender": gender,
            "race_ethnicity": race_ethnicity,
            "parental_level_of_education": parental_level_of_education,
            "lunch": lunch,
            "test_preparation_course": test_preparation_course,
            "reading_score": reading_score,
            "writing_score": writing_score,
        }

        try:
            result = predict_math_score(raw_input)
        except ArtifactsNotFoundError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            st.error(f"An unexpected error occurred: {exc}")
            return

        if not result["success"]:
            for err in result["errors"]:
                st.warning(err)
            return

        st.subheader("Prediction Result")
        st.success(f"Predicted Math Score: **{result['prediction']:.1f} / 100**")
        st.progress(min(100, max(0, int(result["prediction"]))) / 100)


def page_model_metrics(artifacts: dict):
    st.header("Model Metrics")

    metrics = artifacts["metrics"]

    col1, col2, col3 = st.columns(3)
    col1.metric("R² Score", f"{metrics['r2']:.4f}")
    col2.metric("MAE", f"{metrics['mae']:.2f}")
    col3.metric("RMSE", f"{metrics['rmse']:.2f}")

    st.caption(
        f"Evaluated on a held-out test set of {metrics['n_test']} students "
        f"(trained on {metrics['n_train']})."
    )

    st.subheader("Actual vs. Predicted (Test Set)")
    meta = artifacts["feature_meta"]["actual_vs_predicted"]
    chart_df = pd.DataFrame(
        {"Actual": meta["y_test"], "Predicted": meta["y_pred"]}
    )
    st.scatter_chart(chart_df, x="Actual", y="Predicted")

    st.subheader("Top Feature Coefficients")
    coeff_df = pd.DataFrame(metrics["top_coefficients"])
    st.dataframe(coeff_df, width="stretch", hide_index=True)
    st.bar_chart(coeff_df.set_index("feature")["coefficient"])

    st.info(
        "Note: the notebook's original `average_score` feature was "
        "excluded from this model because it is mathematically derived "
        "from the target (`math_score`) and therefore leaks the answer. "
        "See `utils.py` for details."
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    try:
        df = get_dataset()
    except FileNotFoundError:
        st.error(
            "Dataset file not found. Make sure "
            "`data/StudentsPerformance.csv` exists in the project directory."
        )
        return
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load dataset: {exc}")
        return

    page = render_sidebar(df)

    try:
        artifacts = get_artifacts()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Failed to load or train model artifacts: {exc}")
        return

    if page == "Dataset Overview":
        page_dataset_overview(df)
    elif page == "Feature Statistics":
        page_feature_statistics(df)
    elif page == "Visualizations":
        page_visualizations(df)
    elif page == "Predict Math Score":
        page_prediction_form(df, artifacts)
    elif page == "Model Metrics":
        page_model_metrics(artifacts)


if __name__ == "__main__":
    main()

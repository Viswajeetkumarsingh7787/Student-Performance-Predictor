# 🎓 Student Math Score Predictor

A production-ready Streamlit application that predicts a student's
**math score** from demographic and academic attributes, converted
from an exploratory Jupyter notebook (`start.ipynb`) into a modular,
deployable app.

## Project Structure

```
student_score_app/
├── app.py                      # Streamlit UI (entry point)
├── train.py                    # Training pipeline (run once, saves artifacts)
├── predict.py                  # Inference-only pipeline (loads artifacts, never retrains)
├── utils.py                    # Shared constants + preprocessing functions
├── requirements.txt            # Pinned dependencies
├── README.md                   # This file
├── data/
│   └── StudentsPerformance.csv # Source dataset
└── artifacts/                  # Auto-generated on first run (git-ignored)
    ├── model.pkl                # Trained LinearRegression model
    ├── encoded_columns.pkl      # One-hot column order from training
    ├── metrics.pkl              # R2 / MAE / RMSE + top coefficients
    └── feature_meta.pkl         # Widget ranges + category options
```

## What Changed vs. the Original Notebook

The notebook's pipeline (cleaning → text standardization → feature
engineering → one-hot encoding → train/test split → Linear
Regression → evaluation) is preserved exactly, **with one deliberate
fix**: the notebook's `average_score` feature
(`(math + reading + writing) / 3`) is mathematically derived from the
target (`math_score`) itself. Feeding it into the model is a data
leak — it also can't be computed for a brand-new student whose math
score isn't known yet, which is exactly what the app needs to
predict. `average_score` is therefore excluded from the model's
feature set (see the note in `utils.py`). Every other transformation,
including the `test_prep_completed` and `parent_edu_level` engineered
features, is preserved as-is.

All plotting (`matplotlib`/`seaborn`) has been replaced with native
Streamlit charts, and all `print()`/`display()` notebook output has
been replaced with UI elements.

## How It Works

1. **First run**: `app.py` checks if trained artifacts exist in
   `artifacts/`. If not, it calls `train.py` once to fit the model
   and save all artifacts to disk.
2. **Every subsequent run**: artifacts are loaded from disk — the
   model is **never retrained** during prediction. Loading is cached
   with `st.cache_resource` so it only happens once per session.
3. **Prediction**: `predict.py` applies the exact same cleaning,
   feature-engineering, and one-hot-encoding steps used at training
   time (via shared functions in `utils.py`), aligns the resulting
   columns to the training-time column order, and calls
   `model.predict()`.
4. You can force a fresh training run at any time with the
   **"🔁 Retrain model"** button in the sidebar.

## Running Locally

```bash
# 1. Create and activate a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`. The model
trains once on first launch (a few seconds) and reuses saved
artifacts afterward.

## Deploying to Streamlit Cloud

1. Push this project (including `data/StudentsPerformance.csv`) to a
   GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and click
   **"New app"**.
3. Select your repository, branch, and set the main file path to
   `app.py`.
4. Click **Deploy**. Streamlit Cloud will install
   `requirements.txt` and launch the app automatically.
5. On first load, the app will train the model and save the
   artifacts inside the app's ephemeral filesystem — no manual setup
   needed. (Streamlit Cloud's filesystem resets on redeploy, so the
   model retrains automatically the next time the app boots after a
   redeploy — this is expected and takes only a couple of seconds.)

No hardcoded paths are used anywhere in the codebase; all paths are
resolved relative to the project directory via `pathlib`, so the app
runs identically locally, in Docker, or on Streamlit Cloud.

## Requirements

- Python 3.11+
- See `requirements.txt` for pinned package versions.

## Model Details

- **Algorithm**: `sklearn.linear_model.LinearRegression`
- **Target**: `math_score` (auto-detected as the only purely numeric,
  non-engineered column not needed as a predictor input)
- **Features**: reading score, writing score, gender, race/ethnicity,
  parental level of education, lunch type, test preparation course,
  plus two engineered features (`test_prep_completed`,
  `parent_edu_level`)
- **Split**: 80% train / 20% test, `random_state=42`
- **Metrics** (on held-out test set): R², MAE, RMSE — viewable live in
  the app's "Model Metrics" tab.

## Regenerating Artifacts Manually

```bash
python train.py
```

This overwrites everything in `artifacts/` with a freshly trained
model.

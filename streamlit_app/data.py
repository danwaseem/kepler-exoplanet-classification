"""Data and model loading for the Streamlit demo. Read-only: nothing is trained or written."""
import warnings
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MATRIX = ROOT / "data" / "processed" / "proposed_primary_matrix_unimputed.csv"
FINAL = RESULTS / "final_test" / "test_predictions.csv"
METRICS = RESULTS / "final_test" / "metrics_summary.csv"
CENTROID = RESULTS / "person3" / "centroid_sensitivity" / "summary.csv"
MODEL_PATHS = {
    "Random Forest": RESULTS / "person3" / "random_forest" / "tuned_forest.joblib",
    "Pruned Decision Tree": RESULTS / "person3" / "decision_tree" / "stage3" / "selected_development_tree.joblib",
}
ID, TARGET = "kepoi_name", "koi_disposition"
# The seven classifiers, in the column names used by test_predictions.csv.
CLASSIFIERS = ["Random Forest", "RBF SVM", "Logistic Regression", "Pruned Decision Tree",
               "Linear SVM", "KNN", "Naive Bayes"]


def rel(path):
    return str(Path(path).relative_to(ROOT))


@st.cache_data(show_spinner=False)
def load_predictions():
    return pd.read_csv(FINAL)


@st.cache_data(show_spinner=False)
def load_metrics():
    df = pd.read_csv(METRICS)
    return df[df["model"].isin(CLASSIFIERS + ["Majority baseline"])].copy()


@st.cache_data(show_spinner=False)
def load_centroid():
    return pd.read_csv(CENTROID)


@st.cache_data(show_spinner=False)
def find_importance_file():
    hits = sorted(RESULTS.rglob("forest_permutation_importance.csv"))
    return hits[0] if hits else None


@st.cache_data(show_spinner=False)
def load_importance():
    path = find_importance_file()
    if path is None:
        raise FileNotFoundError("forest_permutation_importance.csv was not found under results/")
    return pd.read_csv(path), rel(path)


@st.cache_data(show_spinner=False)
def load_test_rows():
    """Feature rows for the final-test KOIs only (development KOIs are never exposed)."""
    ids = set(load_predictions()[ID])
    df = pd.read_csv(MATRIX)
    return df[df[ID].isin(ids)].set_index(ID)


@st.cache_resource(show_spinner=False)
def _load(name):
    """Load one saved artifact. Raises on any problem, so a failure is never cached (copying in a missing
    file and pressing a button works without restarting the app)."""
    path = MODEL_PATHS[name]
    if not path.exists():
        hint = " Copy it from the shared Google Drive file into that folder." if name == "Random Forest" else ""
        raise RuntimeError(f"File not found: {rel(path)}.{hint}")
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            art = joblib.load(path)
    except Exception as exc:  # noqa: BLE001 - show any load problem to the presenter
        raise RuntimeError(f"Could not load model: {type(exc).__name__}: {str(exc)[:200]}") from exc
    bad = [str(w.message) for w in caught if "version" in str(w.message).lower()]
    if bad:
        raise RuntimeError(f"scikit-learn version mismatch, so live inference is disabled. {bad[0][:200]}")
    if not isinstance(art, dict) or "pipeline" not in art or "feature_columns" not in art:
        raise RuntimeError("Unexpected artifact format (expected pipeline and feature_columns).")
    return art


def load_model(name):
    """Return (artifact, error). The artifact is a dict with 'pipeline' and 'feature_columns'."""
    try:
        return _load(name), None
    except RuntimeError as exc:
        return None, str(exc)


def live_predict(name, koi):
    """Run the saved pipeline on one KOI. Returns dict with prediction, classes, proba (or None)."""
    art, err = load_model(name)
    if err:
        raise RuntimeError(err)
    row = load_test_rows().loc[[koi]]
    X = row[art["feature_columns"]]  # exact saved feature order
    pipe = art["pipeline"]
    pred = pipe.predict(X)[0]
    proba = pipe.predict_proba(X)[0] if hasattr(pipe, "predict_proba") else None
    return {"prediction": pred, "classes": list(pipe.classes_), "proba": proba}


def find_presets(preds):
    """Pick one real KOI per scenario from the saved final-test predictions."""
    rf, dt, y = preds["Random Forest"], preds["Pruned Decision Tree"], preds[TARGET]
    out = {}
    ok = preds[(rf == y) & (dt == y) & (y == "CONFIRMED")]
    out["correct"] = (ok if len(ok) else preds[rf == y])[ID].iloc[0]
    d = preds[(rf == y) & (dt != y)]
    out["disagree"] = (d if len(d) else preds[rf != dt])[ID].iloc[0]
    both = preds[(rf != y) & (dt != y)]
    out["hard"] = "K07675.01" if "K07675.01" in set(both[ID]) else both[ID].iloc[0]
    return out

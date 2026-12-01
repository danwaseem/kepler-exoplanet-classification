"""State tests for the Streamlit demo. Read-only: nothing is trained and no file is written.

Run from the repository root (the root `pytest` does not collect this folder):
    .venv/bin/python -m pytest streamlit_app/test_app.py -q

Needs the packages in requirements.txt. The Random Forest tests are skipped when
results/person3/random_forest/tuned_forest.joblib is not on this computer.
"""
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402

APP = str(HERE / "app.py")
HARD = "K07675.01"
FOREST_OK = D.MODEL_PATHS["Random Forest"].exists()
needs_forest = pytest.mark.skipif(not FOREST_OK, reason="Random Forest artifact is not on this computer")


def run_app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception
    return at


def markdown(at):
    return " ".join(m.value for m in at.markdown)


def card_counts(at):
    """Counts inside the 'How All 7 Models Predicted This KOI' card block only."""
    blocks = [m.value for m in at.markdown if "class='rg'" in m.value]
    assert len(blocks) == 1, "replay card block not found"
    return {"cards": blocks[0].count("<div class='chip"), "hidden": blocks[0].count(">hidden<"),
            "marks": blocks[0].count("class='mk'")}


def prediction(at):
    m = re.search(r"class='pred'[^>]*>([^<]+)<", markdown(at))
    return m.group(1) if m else None


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()


@pytest.fixture(autouse=True)
def fresh_model_cache():
    D._load.clear()
    yield
    D._load.clear()


def test_initial_screen_hides_the_answers():
    at = run_app()
    assert [t.label for t in at.tabs] == ["Live Model Prediction", "Model Comparison", "Feature Importance"]
    assert "mode" not in [r.key for r in at.radio]  # no visible mode selector
    assert card_counts(at) == {"cards": 7, "hidden": 7, "marks": 0}
    assert prediction(at) is None
    assert "NASA archive:" not in markdown(at)


def test_decision_tree_is_live_and_matches_the_record():
    at = run_app()
    at.session_state["model_choice"] = "Pruned Decision Tree"
    at.run()
    at.button(key="go").click().run()
    recorded = D.load_predictions().set_index(D.ID).loc[at.session_state["koi"], "Pruned Decision Tree"]
    assert prediction(at) == recorded
    assert "LIVE INFERENCE" in markdown(at) and "SAVED REPLAY" not in markdown(at)
    assert "Reproducibility check passed" in markdown(at)
    assert card_counts(at) == {"cards": 7, "hidden": 0, "marks": 7}


@needs_forest
def test_random_forest_is_live_and_matches_the_record():
    at = run_app()
    at.button(key="go").click().run()
    recorded = D.load_predictions().set_index(D.ID).loc[at.session_state["koi"], "Random Forest"]
    assert prediction(at) == recorded
    assert "LIVE INFERENCE" in markdown(at)
    assert card_counts(at) == {"cards": 7, "hidden": 0, "marks": 7}


def test_difficult_example_message_only_after_predict():
    at = run_app()
    click(at, "Both wrong")
    assert at.session_state["koi"] == HARD
    assert "share the same blind spots" not in markdown(at)
    assert card_counts(at)["hidden"] == 7
    rec = D.load_predictions().set_index(D.ID).loc[HARD]
    assert rec["koi_disposition"] == "FALSE POSITIVE" and all(rec[c] == "CANDIDATE" for c in D.CLASSIFIERS)
    at.session_state["model_choice"] = "Pruned Decision Tree"
    at.run()
    at.button(key="go").click().run()
    assert "share the same blind spots" in markdown(at)
    assert "INCORRECT" in markdown(at)


def test_missing_model_needs_an_explicit_replay_choice(monkeypatch):
    monkeypatch.setitem(D.MODEL_PATHS, "Random Forest", HERE / "does_not_exist.joblib")
    at = run_app()
    assert at.button(key="go").disabled                      # no silent replay
    assert prediction(at) is None
    assert "not live inference" in at.warning[0].value
    fallback = next(b for b in at.button if b.key == "fallback")
    assert fallback.label == "Use Saved Prediction Replay"
    fallback.click().run()
    assert at.button(key="go").label == "Show saved Random Forest result"
    assert "SAVED REPLAY MODE" in markdown(at)
    at.button(key="go").click().run()
    assert "SAVED REPLAY" in markdown(at) and "LIVE INFERENCE" not in markdown(at)
    assert card_counts(at) == {"cards": 7, "hidden": 0, "marks": 7}
    at.session_state["model_choice"] = "Pruned Decision Tree"   # the tree still runs live
    at.run()
    assert at.button(key="go").label == "Predict with Decision Tree" and not at.button(key="go").disabled


def test_failed_reproducibility_check_is_rejected(monkeypatch):
    real = D.live_predict
    monkeypatch.setattr(D, "live_predict", lambda name, koi: {**real(name, koi), "prediction": "NOT A CLASS"})
    at = run_app()
    at.session_state["model_choice"] = "Pruned Decision Tree"
    at.run()
    at.button(key="go").click().run()
    assert "VERIFICATION ERROR" in at.error[0].value
    assert prediction(at) is None                              # not shown as a valid result
    assert card_counts(at) == {"cards": 7, "hidden": 7, "marks": 0}


def test_comparison_metric_switch_keeps_the_saved_numbers():
    at = run_app()
    metrics = D.load_metrics().set_index("model")
    for key in ("macro_f1", "accuracy", "macro_precision", "macro_recall"):
        at.radio(key="metric").set_value(key).run()
        assert not at.exception
        best = metrics.drop("Majority baseline")[key].max()
        assert f"{best:.3f}" in markdown(at)

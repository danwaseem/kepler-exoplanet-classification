# DATA 245 Streamlit Demo (3 minutes)

A classroom demo for the exoplanet classification project. It reads saved results and runs two saved models.
The NASA label and the seven recorded predictions stay hidden until you press the button.
It never trains a model, never reruns the final test, and never writes to `results/` or `data/`.

## Launch (from the repository root, with the project environment)

```bash
source .venv/bin/activate          # Python 3.14, scikit-learn 1.9.1, as in requirements.txt
pip install -r streamlit_app/requirements.txt   # adds Streamlit and Plotly only
cd streamlit_app && streamlit run app.py
```

One line: `cd streamlit_app && ../.venv/bin/streamlit run app.py` (opens http://localhost:8501).
Running from `streamlit_app/` applies the dark theme file. The app works offline.

The fonts (Domine, IBM Plex) and the nebula image are bundled in `static/`, so the look is the same offline.
Streamlit has no file watcher here, so restart the app after editing `style.py` or `data.py`.

Check everything before class: `.venv/bin/python streamlit_app/verify_demo.py`

App state tests (live result matches the record, hidden answers, fallback, failed check): `.venv/bin/python -m pytest streamlit_app/test_app.py -q`. The root `pytest` does not collect this folder.

## Files needed on the presenting laptop

- `results/person3/random_forest/tuned_forest.joblib` (about 10 MB, from the shared Drive, not in GitHub)
- `results/person3/decision_tree/stage3/selected_development_tree.joblib` (in GitHub)
- `streamlit_app/static/` (fonts and nebula image, in GitHub)
- `data/processed/proposed_primary_matrix_unimputed.csv`, `results/final_test/*`, `results/person3/*`

There is no mode switch. Live inference is used whenever the selected saved model loads. Saved replay appears only as a clearly labeled fallback. After Predict, the seven recorded predictions are revealed in the replay section.

## What is live and what is replay

| Item | Source |
| --- | --- |
| Random Forest, Pruned Decision Tree prediction | Live inference with the saved pipeline and saved `feature_columns` order. Checked against `test_predictions.csv`. A mismatch shows a red verification error. |
| Other five classifiers | Recorded predictions in `results/final_test/test_predictions.csv`. Never live. |
| Model Comparison | `results/final_test/metrics_summary.csv`. The majority baseline is shown in gray and labeled "not a team model". |
| Feature Importance | `results/person3/feature_importance/forest_permutation_importance.csv` (development validation folds) |
| 76 vs 56 features | `results/person3/centroid_sensitivity/summary.csv`, development cross-validation (5 grouped folds), not final test |

Only KOIs from the evaluated final test set (1,820) can be selected.

## Three-minute presenter script

Estimated navigation: about 12 clicks, 0.15 s each for the app and about 2 s each for you, so about 25 s of clicking and 155 s of talking. Leave the centroid expander closed unless a question asks for it.

- 0:00 to 0:15: "This is a small app on top of our saved models. Everything you see uses real NASA KOIs from our final test set, which the models never saw in training."
- 0:15 to 0:45: Preset 1 is already selected. Point at the signal-to-noise and centroid cards. Click **Predict with Random Forest**. "Live inference. The model says CONFIRMED, NASA says CONFIRMED, and the check against our recorded result passed." Show the probability bars.
- 0:45 to 1:15: Click preset 2, **Models disagree**. Predict with Random Forest, switch to **Pruned Decision Tree**, click **Predict with Decision Tree**. Point to the replay table: "The other five models are recorded results, not running live."
- 1:15 to 1:30: Click preset 3, **Both wrong** (K07675.01). Predict. "NASA says FALSE POSITIVE. All seven models said CANDIDATE. Models share the same blind spots, and CANDIDATE is the hardest class."
- 1:30 to 2:15: Open **Model Comparison**. "Random Forest has the best final test macro-F1, 0.820. RBF SVM is 0.797. Simpler models are easier to explain." Click Accuracy once if time allows.
- 2:15 to 2:45: Open **Feature Importance**. "Signal-to-noise is how clearly the transit is measured. The two centroid offsets say where the signal comes from on the sky. NASA vetting uses these too. This shows what the model relies on, not a physical cause."
- 2:45 to 3:00: "Random Forest was best, and it leans on the same checks astronomers use. Back to the slides."

## Classroom checklist

1. Charge the laptop. Close other apps. Turn off notifications.
2. Run `verify_demo.py`. It must print ALL PASSED.
3. Start the app 5 minutes early. Open it in Chrome at full screen, The layout fits one screen at 1366x768 and 1920x1080 without scrolling.
4. Click once through all three tabs and press Predict once so the model is warm.
5. Return to the first tab and preset 1.

## Backup procedure

- Random Forest file missing or wrong scikit-learn version: the result panel says "Model not available" and the Predict button is disabled. Click **Use Saved Prediction Replay**. The button then reads "Show saved Random Forest result", an amber "SAVED REPLAY MODE" tag appears, and no model runs. Say so out loud. Choosing the Decision Tree uses live inference again if its file loads.
- The Pruned Decision Tree still runs live if only the forest file is missing.
- Streamlit will not start: run `python demo/predict_koi.py --kepoi K00752.01 K07675.01` in a terminal, or show the slides.
- Nothing needs the internet, Google Drive, or GitHub during the talk.

## Credits
Third-party fonts and the background image are listed with their licenses and credits in `static/NOTICE.md`. The footer of the app also credits NASA, ESA, CSA and STScI for the image.

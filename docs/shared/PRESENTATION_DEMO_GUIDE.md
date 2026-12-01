# DATA 245 Presentation: Code Walkthrough and Live Demo Guide

**Group 4 · Exoplanet Classification Using Machine Learning**
Sanjana Reddy Katham · Venkata Sai Bhavana Yarrapragada · Danish Waseem · Nathan Pak

This guide is for the live parts of our 20-minute presentation. The HTML slides are already submitted and are **not** changed. Everything here happens on slide 13 (Code walkthrough) and slide 14 (Live demo).

> **Ground rules for the live parts**
> - We only open code and run saved models. Nothing is retrained.
> - The final test is not rerun. All expected results below come from `results/final_test/`.
> - Every code snippet in this guide is copied exactly from the repository, with its real line numbers.

---

## Contents

1. [Presentation timing (20 minutes)](#1-presentation-timing-20-minutes)
2. [Code walkthrough (90 seconds, slide 13)](#2-code-walkthrough-90-seconds-slide-13)
3. [Streamlit demo (90 seconds, slide 14)](#3-streamlit-demo-90-seconds-slide-14)
4. [Test review: `tests/test_stage1.py`](#4-test-review-teststest_stage1py)
5. [Classroom checklist](#5-classroom-checklist)
6. [Verification record](#6-verification-record)

---

## 1. Presentation timing (20 minutes)

The times for slides come from the speaker notes in our submitted HTML deck. The only changes are on slides 13 and 14.

| # | Slide | Presenter | Time | Ends at |
|---|---|---|---|---|
| 1 | Title | Any | 0:20 | 0:20 |
| 2 | Problem statement | Any | 0:45 | 1:05 |
| 3 | Data and setup | Any | 1:00 | 2:05 |
| 4 | How we evaluated | Any | 0:45 | 2:50 |
| 5 | Logistic Regression · Naive Bayes | Sanjana | 1:00 | 3:50 |
| 6 | KNN · SVM | Bhavana | 1:00 | 4:50 |
| 7 | Decision Tree · Random Forest | Danish | 1:00 | 5:50 |
| 8 | Feature importance | Danish | 0:45 | 6:35 |
| 9 | PCA · K-Means | Nathan | 1:00 | 7:35 |
| 10 | Development comparison | Danish | 0:45 | 8:20 |
| 11 | Final test | Danish | 1:15 | 9:35 |
| 12 | The centroid question | Danish | 0:45 | 10:20 |
| **13** | **Code walkthrough (VS Code)** | **All four** | **1:30** | **11:50** |
| **14** | **Live demo (Streamlit)** | **Danish** | **1:30** | **13:20** |
| 15 | Lessons learned | All four | 1:15 | 14:35 |
| 16 | Technical difficulties | Any | 0:45 | 15:20 |
| 17 | Limitations and next steps | Any | 0:45 | 16:05 |
| 18 | CRediT statement | Any | 0:15 | 16:20 |
| 19 | Tools used | Any | 0:15 | 16:35 |
| | Switching windows (slides to VS Code to browser to slides) | Danish | 0:30 | 17:05 |
| | **Questions and buffer** | All | **2:55** | **20:00** |

**Totals**

| Part | Time |
|---|---|
| Slides 1 to 12 and 15 to 19 | 13:35 |
| Code walkthrough | 1:30 |
| Streamlit demo | 1:30 |
| Window switching | 0:30 |
| Questions and buffer | 2:55 |
| **Total** | **20:00** |

**No speaking-time cuts are required.** The slide notes total 16:05. Slide 13 grows from 1:00 to 1:30 (+0:30), and slide 14 stays at 1:30. With 0:30 for switching windows, we finish at 17:05 and keep 2:55 for questions.

### Checkpoints and emergency cuts

Keep a phone timer visible. If we are behind at a checkpoint, make the cut listed.

| Checkpoint | Target | If late, cut this |
|---|---|---|
| Start slide 13 (code) | 10:20 | Slide 11 Final test: say only the RF score and the CI (save 0:15). Slide 12: one sentence only (save 0:20). |
| Start slide 15 (lessons) | 13:20 | Skip the Streamlit "disagree" example (save 0:30). |
| Start slide 18 (CRediT) | 16:05 | Slide 16: talk about one row instead of two (save 0:20). |

---

## 2. Code walkthrough (90 seconds, slide 13)

### How it works

- **Danish drives the keyboard.** Each teammate speaks about their own code while Danish switches tabs. This saves the time of passing the laptop.
- The VS Code tabs are opened in this exact order before class (see the [checklist](#5-classroom-checklist)). Switch tabs with **Ctrl+1 to Ctrl+7** on macOS.
- The slide says "open the GitHub repository live". We open the same files from the local clone instead, so the demo does not depend on classroom Wi-Fi. Say this once: *"This is our GitHub repository, opened locally."*

### Running order

| Order | Tab | Presenter | File | Lines | Time |
|---|---|---|---|---|---|
| 1 | Ctrl+1 | Danish | `src/exoplanet/splits.py` | 33 to 43 | 0:15 |
| 2 | Ctrl+2 | Sanjana | `experiments/person1_baselines/person1_models.py` | 90 to 100 | 0:15 |
| 3 | Ctrl+3 | Bhavana | `src/exoplanet/models/person2_knn_svm/models.py` | 44 to 57 | 0:15 |
| 4 | Ctrl+4, Ctrl+5 | Danish | `src/exoplanet/stage3.py`, `src/exoplanet/stage4.py` | 167 to 178, 160 to 171 | 0:15 |
| 5 | Ctrl+6 | Nathan | `experiments/person4_pca_clustering/person4_final_experiments.py` | 151 to 156 | 0:15 |
| 6 | Ctrl+7 | Danish | `scripts/run_final_test.py` | 503 to 512 | 0:15 |
| | | | | **Total** | **1:30** |

Each script below is about 35 words, which takes about 15 seconds at a calm pace.

---

### 2.1 Shared grouped cross-validation (Danish, 0:15)

| | |
|---|---|
| **File** | `src/exoplanet/splits.py` |
| **Function** | `assign_splits()`, lines 22 to 74. Snippet: lines 33 to 43 |

```python
    y = frame[TARGET_COLUMN].to_numpy()
    groups = frame[GROUP_COLUMN].to_numpy()
    holdout = StratifiedGroupKFold(
        n_splits=HOLDOUT_N_SPLITS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )
    folds = list(holdout.split(np.zeros(len(frame)), y, groups))
    _development, test_pos = folds[HOLDOUT_FOLD_INDEX]
    partition = np.full(len(frame), "development", dtype=object)
    partition[test_pos] = "test"
```

**What it does:** `StratifiedGroupKFold` uses the host star (`kepid`) as the group. All signals from one star go to the same side, so no star is in both training and test. Fold 0 of this split becomes the locked test set.

**Say:**
> "This is the split everyone used. The group is the host star, so one star's signals never appear in both training and test. Fold zero becomes our locked test set, and the same function makes the five development folds."

---

### 2.2 Logistic Regression and Naive Bayes (Sanjana, 0:15)

| | |
|---|---|
| **File** | `experiments/person1_baselines/person1_models.py` |
| **Function** | `make_model()`, lines 82 to 101. Snippet: lines 90 to 100 |

```python
    if kind in LR_KINDS:
        return _with_scaling(make_logistic(kind, C))
    log_step = ("log", FunctionTransformer(signed_log1p))
    if kind == "nb_a_standardized":
        return _with_scaling(GaussianNB())
    if kind == "nb_b_signed_log":
        return _with_scaling(GaussianNB(), middle=[log_step])
    if kind == "nb_c_log_spearman":
        return _with_scaling(
            GaussianNB(), middle=[log_step, ("prune", SpearmanPruner(SPEARMAN_THRESHOLD))]
        )
```

**What it does:** One function builds every Person 1 model as a pipeline. Logistic Regression gets imputation and scaling. Naive Bayes variant B adds a signed log transform before scaling, which fixed the skewed features.

**Say:**
> "One function builds all my models. Logistic Regression goes into the shared imputation and scaling pipeline. For Naive Bayes, adding a signed log step fixed the skewed features and raised macro-F1 from 0.574 to 0.670."

---

### 2.3 KNN and SVM (Bhavana, 0:15)

| | |
|---|---|
| **File** | `src/exoplanet/models/person2_knn_svm/models.py` |
| **Functions** | `make_knn()` lines 44 to 46, `make_linear_svm()` lines 49 to 52, `make_rbf_svm()` lines 55 to 57 |

```python
def make_knn(*, scale: bool = True, **params) -> Pipeline:
    """K-nearest neighbours. Use scale=True except for the scaling experiment."""
    return _pipeline(KNeighborsClassifier(**params), scale=scale)


def make_linear_svm(*, scale: bool = True, **params) -> Pipeline:
    """Linear support vector machine (one-vs-rest)."""
    params.setdefault("max_iter", 10000)
    return _pipeline(LinearSVC(**params), scale=scale)


def make_rbf_svm(*, scale: bool = True, **params) -> Pipeline:
    """Support vector machine with an RBF kernel."""
    return _pipeline(SVC(kernel="rbf", **params), scale=scale)
```

**What it does:** Each factory returns a fresh pipeline: median imputation, then a `StandardScaler` (because `scale=True` by default), then the model. `scale=False` is used only for the scaling experiment.

**Say:**
> "These three functions build KNN, linear SVM and RBF SVM. Scaling is on by default. Without it, the RBF SVM scored only 0.26 macro-F1. With scaling, it reached 0.78, and after tuning, 0.789, our second-best model."

---

### 2.4 Decision Tree pruning and Random Forest (Danish, 0:15)

**Tab Ctrl+4**

| | |
|---|---|
| **File** | `src/exoplanet/stage3.py` |
| **Function** | `evaluate_configuration()`, lines 157 to 214. Snippet: lines 167 to 178 |

```python
    for fold_id in range(5):
        train = folds != fold_id
        valid = folds == fold_id
        if frame.loc[train, GROUP_COLUMN].isin(frame.loc[valid, GROUP_COLUMN]).any():
            raise RuntimeError(f"Fold {fold_id} shares a host star with its training rows.")
        pipeline = make_tree_pipeline(
            params["max_depth"],
            min_samples_split=int(params["min_samples_split"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            ccp_alpha=float(params["ccp_alpha"]),
        )
        pipeline.fit(x.loc[train], y.loc[train])
```

**Tab Ctrl+5**

| | |
|---|---|
| **File** | `src/exoplanet/stage4.py` |
| **Function** | `make_forest_pipeline()`, lines 153 to 174. Snippet: lines 160 to 171 |

```python
                RandomForestClassifier(
                    n_estimators=int(params["n_estimators"]),
                    criterion="gini",
                    max_depth=params["max_depth"],
                    min_samples_split=2,
                    min_samples_leaf=int(params["min_samples_leaf"]),
                    max_features=params["max_features"],
                    bootstrap=True,
                    class_weight=params["class_weight"],
                    n_jobs=-1,
                    random_state=RANDOM_SEED,
                ),
```

**What it does:** Stage 3 fits one pruned tree per fold, using cost-complexity pruning (`ccp_alpha`). It also stops if a fold shares a host star with its training rows. Stage 4 builds the Random Forest. The selected forest has 100 trees, `max_depth` 20, `max_features` sqrt, `min_samples_leaf` 2 and balanced class weights.

**Say:**
> "The tree uses cost-complexity pruning, and the code stops if a fold leaks a host star. Pruning cut the train-validation gap from 0.27 to 0.05. The forest has 100 trees and scored highest."

Do **not** say the forest fixed overfitting. Its gap is still 0.17 (slide 7).

---

### 2.5 PCA and K-Means (Nathan, 0:15)

| | |
|---|---|
| **File** | `experiments/person4_pca_clustering/person4_final_experiments.py` |
| **Section** | "E3/E4: clustering sensitivity" (script body, no function). Snippet: lines 151 to 156 |

```python
Z25 = PCA(25, random_state=SEED).fit_transform(Z)
for k in range(2, 11):
    km = KMeans(k, n_init=10, random_state=SEED).fit(Z)
    crow.append(dict(method="KMeans", space="76 std", k=k, **score_labels(km.labels_)))
    km25 = KMeans(k, n_init=10, random_state=SEED).fit(Z25)
    crow.append(dict(method="KMeans", space="PCA 25", k=k, **score_labels(km25.labels_, Z25)))
```

**What it does:** PCA compresses the 76 scaled features to 25 components. K-Means is then run for k from 2 to 10 on both the full space and the 25-component space. The labels are only used afterwards, to score the clusters (ARI).

**Say:**
> "PCA squeezes 76 features into 25 components and keeps 90 percent of the variance. K-Means never sees the labels. With three clusters, the ARI is only 0.036, so the clusters are signal types, not NASA labels."

---

### 2.6 Final test script (Danish, 0:15)

| | |
|---|---|
| **File** | `scripts/run_final_test.py` |
| **Function** | `main()`, lines 496 to 538. Snippet: lines 503 to 512 |

```python
    if args.run and (OUT / "run_record.json").exists():
        print("results/final_test/run_record.json exists. The test is run once. Stopping.")
        return 2

    try:
        checks, dev, columns = run_checks()
    except CheckFailed as error:
        print(f"CHECK FAILED: {error}")
        print("Do not score the test set.")
        return 1
```

**What it does:** If a run record already exists, the script refuses to score the test set again. Before scoring, `run_checks()` verifies the dataset and split checksums, the row counts, the saved models and a fold-0 smoke test. If any check fails, the test set is never read.

**Say:**
> "The final test can only run once. If a run record exists, it stops. Before reading any test row, it checks the data checksums, row counts and saved models. If anything fails, the test is not scored."

Then say: *"Now let's see those saved models make predictions."* and switch to the browser.

---

## 3. Streamlit demo (90 seconds, slide 14)

### What is live and what is replay

| On screen | Source |
|---|---|
| Random Forest and Pruned Decision Tree predictions | **Live inference** with the saved pipelines. Each result is checked against `results/final_test/test_predictions.csv`. |
| The other five models (cards under **How All 7 Models Predicted This KOI**) | **Recorded** test predictions. They are not run live, because only the two tree models were saved as files. The two live-capable models have a cyan border on their card. |

There is no Mode selector. Live inference is used by default whenever the chosen model file loads. Saved replay appears only as an explicit fallback button (see the backup procedure). Until **Predict** is clicked, the NASA label and the seven cards stay hidden.

All selectable KOIs come from the 1,820-row final test set. These KOIs were scored once already in the final test. The demo shows the same predictions again. It is **not** a new evaluation.

### Launch (start 5 minutes before the presentation)

From the repository root on Danish's laptop:

```bash
cd ~/SJSU/data245/Exoplanet-Classification
.venv/bin/python streamlit_app/verify_demo.py          # must end with: ALL PASSED
cd streamlit_app && ../.venv/bin/streamlit run app.py  # opens http://localhost:8501
```

Run from inside `streamlit_app/`, so the dark theme in `streamlit_app/.streamlit/config.toml` is applied.

### Expected results (checked against `results/final_test/test_predictions.csv`)

| Button | KOI | NASA label | Random Forest | Pruned Decision Tree | Other five models |
|---|---|---|---|---|---|
| **Forest correct** (default) | K00752.01 | CONFIRMED | CONFIRMED ✓ | CONFIRMED ✓ | All CONFIRMED |
| **Models disagree** | K00771.01 | FALSE POSITIVE | FALSE POSITIVE ✓ | CONFIRMED ✗ | All FALSE POSITIVE |
| **Both wrong** | K07675.01 | FALSE POSITIVE | CANDIDATE ✗ | CANDIDATE ✗ | All CANDIDATE |

The app shows class probability bars for the two live models. We do not quote probability numbers here; read them off the screen.

### 90-second script (tab: **Live Model Prediction** only)

| Time | Click | Say |
|---|---|---|
| 0:00 to 0:15 | App is already open on **Live Model Prediction**, with **Forest correct** selected (K00752.01). | "This app runs our saved models on real Kepler signals from the final test set. Every live result is checked against our recorded test predictions." |
| 0:15 to 0:35 | Click **Predict with Random Forest**. | "The forest says CONFIRMED, and NASA agrees. These bars are the forest's class probabilities. The check line says the live result matches our saved prediction. The seven cards below show how all seven models predicted this signal." |
| 0:35 to 1:00 | Click **Models disagree** (K00771.01). Click **Predict with Random Forest**. Switch **Choose a trained model** to **Decision Tree**. Click **Predict with Decision Tree**. | "Here NASA says false positive. The forest gets it right, but the pruned tree says confirmed. The other five cards are recorded results from our final test, not live runs." |
| 1:00 to 1:25 | Click **Both wrong** (K07675.01). Click **Predict with Decision Tree**. | "This is the example from our slide. NASA says false positive, and all seven models said candidate. Candidate is the hardest class for every model. The note on screen says the same." |
| 1:25 to 1:30 | Switch back to the slides. | "Back to the slides for what we learned." |

**Skip the Model Comparison and Feature Importance tabs.** Slides 8, 10 and 11 already show those charts. Open them only if a question asks.

### Backup procedure

| Problem | What to do | Say |
|---|---|---|
| The Random Forest file is missing or will not load | Click **Use Saved Prediction Replay**, then **Show saved Random Forest result**. The result shows an amber **SAVED REPLAY** tag and the button area says **SAVED REPLAY MODE: no model will run**. The Decision Tree still runs live. | "The forest file did not load, so this shows its recorded test prediction." |
| A red **VERIFICATION ERROR** appears | Click **Use Saved Prediction Replay**, then **Show saved ... result**. | "The live result did not match our record, so we are showing the recorded one." |
| Streamlit will not start | Use the command-line demo below. This is the command printed on slide 14. | "Here is the same saved model from the command line." |
| The laptop fails | Stay on slide 14 and explain the K07675.01 example from the slide. | |

**Command-line backup** (in a second terminal tab, ready before class):

```bash
cd ~/SJSU/data245/Exoplanet-Classification
.venv/bin/python demo/predict_koi.py --kepoi K00752.01 K00771.01 K07675.01
```

The slide shows `--sample 5`, which picks 5 test KOIs with seed 245. That also works. The `--kepoi` version is better for us, because it shows the same three KOIs as the script above.

---

## 4. Test review: `tests/test_stage1.py`

### Status

The correction to `tests/test_stage1.py` is **committed** on branch `feature/streamlit-demo`, in its first commit (`6f033e2`, "Add classroom Streamlit demo and update classifier source test for team models"). It was written while the Streamlit app was being built, so that `pytest` passes again, and it was reviewed before it was committed. It is part of the Streamlit branch, not a separate pull request. Nothing has been merged into `main`.

### Exact diff

```diff
diff --git a/tests/test_stage1.py b/tests/test_stage1.py
index 1984833..8364f99 100644
--- a/tests/test_stage1.py
+++ b/tests/test_stage1.py
@@ -159,10 +159,22 @@ def test_saved_split_retains_incomplete_kois():
 
 
 def test_source_does_not_train_other_classifiers():
+    """Person 3 and shared code must not train classifiers owned by other people.
+
+    Each teammate's own package under src/exoplanet/models/ may use the classifiers
+    that person owns. Everything else (stage files and shared modules) may not.
+    """
+    models_dir = ROOT / "src" / "exoplanet" / "models"
+    # Classifier names each teammate package is allowed to use.
+    owned = {"person2_knn_svm": {"KNeighbors", "SVC"}}
     for path in (ROOT / "src").rglob("*.py"):
         text = path.read_text(encoding="utf-8")
+        allowed = set()
+        if models_dir in path.parents:
+            allowed = owned.get(path.relative_to(models_dir).parts[0], set())
         for name in ("LogisticRegression", "KNeighbors", "SVC"):
-            assert name not in text, path.name
+            if name not in allowed:
+                assert name not in text, f"{path.name} uses {name}"
         if path.name != "stage4.py":
             assert "RandomForest" not in text, path.name
         if path.name not in {"stage2.py", "stage3.py"}:
```

### Why the test was changed

1. The test `test_source_does_not_train_other_classifiers` was written on 3 Nov 2026 (commit `d087f92`). At that time, `src/` held only shared code and Danish's tree stages. The test checked that no file in `src/` mentions `LogisticRegression`, `KNeighbors` or `SVC`.
2. On 19 Nov 2026, commit `31c2b85` added Bhavana's package `src/exoplanet/models/person2_knn_svm/models.py`. That file uses `KNeighborsClassifier`, `LinearSVC` and `SVC`, as it should.
3. So the **original** test fails on `main`. It was written before teammate packages existed under `src/`.

### Does the change keep the test's purpose?

**Yes, mostly.**

| Check | After the change |
|---|---|
| Stage files and shared modules must not use LR, KNN or SVM | Still enforced |
| Only `stage4.py` may use `RandomForest` | Still enforced (unchanged) |
| Only `stage2.py` and `stage3.py` may use `DecisionTree` | Still enforced (unchanged) |
| Bhavana's package may use `KNeighbors` and `SVC` | Newly allowed, only inside `person2_knn_svm/` |
| Bhavana's package may use `LogisticRegression` | Still blocked |
| Other teammate packages (person1, person3, person4) | Allowed nothing extra. They currently contain none of these names. |

The exception is narrow: one package, two class names, both owned by that person.

### Recommendation

**Keep it.** It is already in the `feature/streamlit-demo` commit history, so the team reviews it together with the app. Say clearly in the pull request description that this commit changes a test, and why.
- Tell Bhavana, because the exception names her package.
- If the team prefers a separate change, move that one file into its own commit and pull request before merging, for example with the message `Allow Person 2 package to use KNN and SVM in classifier-ownership test`.
- If the team prefers not to touch tests before grading, leave `tests/test_stage1.py` as it is on `main` and drop that file from the pull request. The original test will then keep failing on `main`, so say so if asked.

---

## 5. Classroom checklist

### The night before

- [ ] `git status` shows no unexpected changes in `results/`, `data/` or `src/`
- [ ] Random Forest file is present: `ls -la results/person3/random_forest/tuned_forest.joblib` (about 10 MB)
- [ ] Decision Tree file is present: `ls -la results/person3/decision_tree/stage3/selected_development_tree.joblib` (about 12 KB)
- [ ] `.venv/bin/python streamlit_app/verify_demo.py` ends with `ALL PASSED`
- [ ] `.venv/bin/python -m pytest -q` passes (or the team has decided about the test in section 4)
- [ ] Full rehearsal with a timer. Slide 13 starts by 10:20. Slide 15 starts by 13:20.

### 15 minutes before

- [ ] Laptop charged and plugged in. Notifications off (Focus mode on).
- [ ] Close everything except the browser (slides and Streamlit), VS Code and one terminal.
- [ ] Projector resolution checked. The app fits one screen at 1366x768 and 1920x1080.

### VS Code setup

Open the seven files in this order, each at its line:

```bash
cd ~/SJSU/data245/Exoplanet-Classification
code . \
  -g src/exoplanet/splits.py:33 \
  -g experiments/person1_baselines/person1_models.py:90 \
  -g src/exoplanet/models/person2_knn_svm/models.py:44 \
  -g src/exoplanet/stage3.py:167 \
  -g src/exoplanet/stage4.py:160 \
  -g experiments/person4_pca_clustering/person4_final_experiments.py:151 \
  -g scripts/run_final_test.py:503
```

- [ ] Tabs are in the order above. Ctrl+1 to Ctrl+7 jumps to each tab on macOS.
- [ ] Each tab is scrolled so its snippet sits in the middle of the screen
- [ ] Font size **22** (Settings, `editor.fontSize`). Use 24 if the room is large.
- [ ] Hide the sidebar (Cmd+B) and the panel (Cmd+J). Or use Zen mode (Cmd+K then Z, Esc twice to exit).
- [ ] Light or high-contrast theme if the projector washes out dark themes
- [ ] Mark tabs as pinned so they do not close by accident

### Browser setup

| Tab | Content |
|---|---|
| 1 | Submitted HTML slides, full screen |
| 2 | Streamlit app at `http://localhost:8501`, on **Live Model Prediction**, preset **Forest correct** |
| 3 (optional) | `https://github.com/danwaseem/kepler-exoplanet-classification`, only if Wi-Fi works and a question asks for it |

- [ ] Streamlit warmed up: click **Predict with Random Forest** once, then refresh so the result is cleared
- [ ] Browser zoom at 100% (Cmd+0). Full screen (Ctrl+Cmd+F).

### Terminal setup

- [ ] Terminal tab 1: Streamlit is running (do not close it)
- [ ] Terminal tab 2: backup command typed but not run: `.venv/bin/python demo/predict_koi.py --kepoi K00752.01 K00771.01 K07675.01`
- [ ] Terminal font size large enough to read from the back (Cmd+plus)

### Internet and offline

| Item | Needs internet? |
|---|---|
| HTML slides | No (images are embedded) |
| VS Code walkthrough | No (local clone) |
| Streamlit app | No (runs on `localhost`) |
| `demo/predict_koi.py` | No, if `tuned_forest.joblib` is already on the laptop |
| GitHub tab | Yes. Optional only. |

The Random Forest file is not on GitHub. Its Google Drive link is in `demo/predict_koi.py`. Download it the night before, never during class.

### Final verification commands

```bash
cd ~/SJSU/data245/Exoplanet-Classification
.venv/bin/python streamlit_app/verify_demo.py         # demo checks, ends with ALL PASSED
.venv/bin/python -m pytest -q                         # unit tests
.venv/bin/python -m pytest streamlit_app/test_app.py -q  # app state tests (the Random Forest test is skipped if its file is missing)
git status --short                                    # expect only known changes
git diff --stat -- results/ data/ src/                # expect no output
```

`verify_demo.py` is read-only. It checks:
- both saved models load
- all 1,820 live predictions match the recorded test predictions
- the seven macro-F1 values
- the three preset KOIs and K07675.01
- the top three features
- the dataset and split checksums

---

## 6. Verification record

| Check | Result | How |
|---|---|---|
| All referenced source files exist | Pass | Listed each path in the local clone |
| Every snippet matches the source exactly | Pass | Snippets were copied by line number from the files, then compared again line by line |
| Line numbers | Pass | Taken from the same extraction |
| K00752.01: NASA CONFIRMED; RF and DT CONFIRMED | Pass | `results/final_test/test_predictions.csv` |
| K00771.01: NASA FALSE POSITIVE; RF FALSE POSITIVE; DT CONFIRMED | Pass | Same file |
| K07675.01: NASA FALSE POSITIVE; all seven models CANDIDATE | Pass | Same file |
| Presets match the app's own selection rule (`find_presets()` in `streamlit_app/data.py`) | Pass | Applied the same rule to the saved predictions |
| Test macro-F1: RF 0.820, RBF SVM 0.797, LR 0.773, DT 0.768, Linear SVM 0.765, KNN 0.729, NB 0.673 | Pass | `results/final_test/metrics_summary.csv` |
| Forest settings (100 trees, depth 20, sqrt, leaf 2, balanced) | Pass | `results/person3/random_forest/model_config.json` |
| Pruning `ccp_alpha` about 0.0011 | Pass | `results/person3/decision_tree/stage3/stage3_metrics.json` |
| K-Means k=3 ARI 0.036 | Pass | `results/person4/final_round/e3_clustering_sensitivity.csv`, row KMeans, 76 std, k=3 |
| Streamlit 1.67.0, Plotly and scikit-learn 1.9.1 installed in `.venv` | Pass | Package folders in `.venv/lib/python3.14/site-packages` |
| Launch commands | Matches `streamlit_app/README.md` | The app was started and checked in a real browser at 1920x1080 and 1366x768 during the final Streamlit review |
| Slide timings total 16:05 before changes, 20:00 with plan | Pass | Summed from the speaker notes in the submitted HTML |
| No scientific code, data, models or results changed | Pass | Only this file was created |

**Run during the final Streamlit review (1 Dec 2026):** `pytest` (24 passed), `verify_demo.py` (ALL PASSED) and the new `streamlit_app/test_app.py` (7 passed) were run on the project `.venv` (macOS, Python 3.14). The `.venv` is built for that machine, so run the [final verification commands](#final-verification-commands) again on Danish's laptop the night before.

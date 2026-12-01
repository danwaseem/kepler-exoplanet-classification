"""Pre-class checks for the Streamlit demo. Read-only.

Run from the repository root:
    .venv/bin/python streamlit_app/verify_demo.py
"""
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(name)


preds = D.load_predictions()
idx = preds.set_index(D.ID)
rows = D.load_test_rows()
check("test rows match predictions file", set(rows.index) == set(preds[D.ID]), f"n={len(rows)}")

for name in D.MODEL_PATHS:
    t = time.perf_counter()
    art, err = D.load_model(name)
    check(f"{name} loads", err is None, f"{time.perf_counter() - t:.2f}s {err or ''}")
    if err:
        continue
    cols = art["feature_columns"]
    check(f"{name} 76 features, all in matrix", len(cols) == 76 and set(cols) <= set(rows.columns), f"n={len(cols)}")
    X = rows.loc[preds[D.ID], cols]
    check(f"{name} uses saved column order", list(X.columns) == list(cols))
    t = time.perf_counter()
    out = art["pipeline"].predict(X)
    batch = time.perf_counter() - t
    check(f"{name} batch predictions == recorded for all {len(preds)}", (out == preds[name].to_numpy()).all(),
          f"batch {batch:.2f}s")
    t = time.perf_counter()
    same = all(D.live_predict(name, k)["prediction"] == idx.loc[k, name] for k in preds[D.ID].iloc[:20])
    check(f"{name} single-KOI live == recorded (20 KOIs)", same,
          f"{(time.perf_counter() - t) / 20 * 1000:.0f} ms each")

m = D.load_metrics()
expect = {"Random Forest": .820, "RBF SVM": .797, "Logistic Regression": .773, "Pruned Decision Tree": .768,
          "Linear SVM": .765, "KNN": .729, "Naive Bayes": .673}
got = m.set_index("model")["macro_f1"]
check("macro-F1 values match the brief", all(abs(got[k] - v) < 0.0006 for k, v in expect.items()),
      str({k: round(got[k], 3) for k in expect}))
check("seven classifiers plus labeled baseline", (m["model"] != "Majority baseline").sum() == 7 and "Majority baseline" in set(m["model"]))

p = D.find_presets(preds)
print("presets:", p)
a, b, c = (idx.loc[p[k]] for k in ("correct", "disagree", "hard"))
check("preset 1: Random Forest correct", a["Random Forest"] == a[D.TARGET])
check("preset 2: Forest and Tree disagree", b["Random Forest"] != b["Pruned Decision Tree"])
check("preset 3: both wrong", c["Random Forest"] != c[D.TARGET] and c["Pruned Decision Tree"] != c[D.TARGET])
k = idx.loc["K07675.01"]
check("K07675.01 is FALSE POSITIVE and all 7 predict CANDIDATE",
      k[D.TARGET] == "FALSE POSITIVE" and all(k[x] == "CANDIDATE" for x in D.CLASSIFIERS))

imp, src = D.load_importance()
check("importance top 3 are snr, dikco, dicco",
      list(imp.sort_values("rank")["column"].head(3)) == ["koi_model_snr", "koi_dikco_msky", "koi_dicco_msky"], src)


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


check("raw CSV checksum", sha(D.ROOT / "data/raw/koi_cumulative_2026-10-06.csv")
      == "a85348f20082d24fb14d4a05a9a44c644b801998fad7cec36f8980eb1f0a69ab")
check("split checksum", sha(D.ROOT / "data/processed/proposed_splits.csv")
      == "d0a2892a312ddfb47ae4fe37650563ec566ee254a98c781598485992442b021a")

print("\nALL PASSED" if not fails else f"\nFAILED: {fails}")
sys.exit(1 if fails else 0)

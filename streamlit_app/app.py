"""DATA 245 classroom demo: Exoplanet classification on NASA Kepler Objects of Interest.

Run from the streamlit_app folder:
    ../.venv/bin/streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import style as S
from style import AMBER, CLASS_COLOR, CORAL, CREAM, CYAN, MUTED, SOFT, pill

st.set_page_config(page_title="Is This Signal a Planet?", page_icon="🪐", layout="wide")
st.markdown(f"<style>{S.CSS}</style>", unsafe_allow_html=True)

# ---------- load required files, fail with clear messages ----------
try:
    preds = D.load_predictions()
    metrics = D.load_metrics()
    rows = D.load_test_rows()
except Exception as exc:  # noqa: BLE001
    st.error(f"Required result files could not be read: {exc}\n\nRun from the repository root and check that "
             "results/final_test/ and data/processed/ exist.")
    st.stop()

preds_idx = preds.set_index(D.ID)
presets = D.find_presets(preds)


def header(eyebrow, title, lede, right=""):
    st.markdown(f"<div style='display:flex;align-items:center;justify-content:space-between;gap:2rem'>"
                f"<div style='flex:1.2'><div class='eyebrow'>{eyebrow}</div><div class='title'>{title}</div>"
                f"<p class='lede'>{lede}</p></div><div style='flex:1;max-width:560px'>{right}</div></div>",
                unsafe_allow_html=True)


def chart_style(fig, h):
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=CREAM, size=16, family="IBM Plex Sans, Arial, sans-serif"),
                      margin=dict(l=0, r=10, t=8, b=8), showlegend=False)
    fig.update_xaxes(gridcolor="rgba(42,55,84,.7)", zeroline=False, tickfont=dict(size=14, color=MUTED))
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)", zeroline=False)
    return fig


def pct(v):
    """Whole percent in the middle range. One decimal near 0 or 100, so a small value is never shown as 0%."""
    if v < 0.001:
        return "<0.1%"
    if v > 0.999:
        return ">99.9%"
    return f"{v:.0%}" if 0.01 <= v <= 0.99 else f"{v * 100:.1f}%"


def clear_result():
    st.session_state.pop("result", None)


def go_replay():
    """Presenter chooses saved replay for the selected model (only offered when live inference is not possible)."""
    st.session_state.setdefault("replay_for", set()).add(st.session_state.model_choice)
    clear_result()


def go_live():
    st.session_state.get("replay_for", set()).discard(st.session_state.model_choice)
    clear_result()


tab1, tab2, tab3 = st.tabs(["Live Model Prediction", "Model Comparison", "Feature Importance"])

# ======================= View 1: live prediction =======================
with tab1:
    if "koi" not in st.session_state:
        st.session_state.koi = presets["correct"]

    def pick(k):
        st.session_state.koi = presets[k]
        clear_result()

    header("DATA 245 · Kepler Objects of Interest", "Is This Signal a Planet?",
           "Pick a real Kepler signal. Each model predicts the label NASA's archive gives it.", S.HERO_SVG)

    row1 = st.columns([1, 1.25], gap="medium")
    row2 = st.columns([1, 1.25], gap="medium")

    # ---- row 1 left: selection
    with row1[0]:
        with st.container(border=True, key="selpanel"):
            st.markdown("<div class='panel-title'>1 · Choose a signal</div>", unsafe_allow_html=True)
            st.selectbox(f"Kepler Object of Interest (final test set, {len(preds):,} KOIs)", preds[D.ID].tolist(), key="koi",
                         on_change=clear_result)
            p1, p2, p3 = st.columns(3)
            p1.button("Forest correct", on_click=pick, args=("correct",), help="Example 1: Random Forest is correct")
            p2.button("Models disagree", on_click=pick, args=("disagree",), help="Example 2: Forest and Tree disagree")
            p3.button("Both wrong", on_click=pick, args=("hard",), help="Example 3: both models are wrong")
            model_name = st.radio("Choose a trained model", ["Random Forest", "Pruned Decision Tree"], key="model_choice",
                                  format_func=lambda v: v.replace("Pruned ", ""), horizontal=True,
                                  on_change=clear_result)
            _, load_err = D.load_model(model_name)
            in_replay = model_name in st.session_state.get("replay_for", set())
            live = load_err is None and not in_replay        # live inference is the default whenever possible
            blocked = load_err is not None and not in_replay  # model missing and replay not chosen yet
            short = {"Random Forest": "Random Forest", "Pruned Decision Tree": "Decision Tree"}[model_name]
            go_clicked = st.button(f"Predict with {short}" if not in_replay else f"Show saved {short} result",
                                   type="primary", key="go", disabled=blocked)
            if in_replay:
                st.markdown("<span class='tag replay'>SAVED REPLAY MODE: no model will run</span>",
                            unsafe_allow_html=True)
                if load_err is None:
                    st.button("Back to live inference", on_click=go_live, key="golive")

    koi = st.session_state.koi
    truth = preds_idx.loc[koi, D.TARGET]
    row = rows.loc[koi]
    with row2[0]:
        with st.container(border=True, key="measpanel"):
            st.markdown("<div class='panel-title'>2 · What Kepler measured</div>", unsafe_allow_html=True)
            meas = [("Signal-to-noise", "koi_model_snr", "{:,.1f}", "", True),
                    ("Centroid offset DIKCO", "koi_dikco_msky", "{:.2f}", " arcsec", True),
                    ("Centroid offset DICCO", "koi_dicco_msky", "{:.2f}", " arcsec", True),
                    ("Planet radius", "koi_prad", "{:,.2f}", " Earths", False),
                    ("Orbital period", "koi_period", "{:,.2f}", " days", False),
                    ("Transit depth", "koi_depth", "{:,.0f}", " ppm", False)]
            cells = ""
            for label, col, fmt, unit, key in meas:
                v = row.get(col, np.nan)
                val = "not measured" if pd.isna(v) else f"{fmt.format(v)}<small>{unit}</small>"
                cells += f"<div class='m{' key' if key else ''}'><div class='l'>{label}</div><div class='v'>{val}</div></div>"
            st.markdown(f"<div class='mgrid'>{cells}</div>", unsafe_allow_html=True)

    # ---- run prediction (same logic as before)
    if go_clicked:
        if live:
            try:
                r = D.live_predict(model_name, koi)
                r["recorded"] = preds_idx.loc[koi, model_name]
                r["koi"], r["model"] = koi, model_name
                st.session_state.result = r
            except Exception as exc:  # noqa: BLE001
                st.session_state.result = {"error": str(exc)}
        else:
            st.session_state.result = {"replay": True, "recorded": preds_idx.loc[koi, model_name],
                                       "koi": koi, "model": model_name}

    # ---- right: result + replay
    with row1[1]:
        with st.container(border=True, key="respanel"):
            res = st.session_state.get("result")
            if blocked and res is None:
                st.markdown("<div class='panel-title' style='color:#F2A65A'>Model not available</div>",
                            unsafe_allow_html=True)
                st.warning(f"{model_name} cannot run live. {load_err} Saved replay shows recorded results, not live inference.")
                st.button("Use Saved Prediction Replay", on_click=go_replay, key="fallback")
            elif res is None:
                st.markdown(
                    "<div class='idle'><div class='orbit'>" + S.IDLE_SVG + "</div>"
                    "<div class='eyebrow muted'>Ready for a prediction</div>"
                    f"<div class='big'>Signal <span style='color:{CYAN}'>{koi}</span></div>"
                    "<div class='steps'><div class='step'><b>1</b>Pick a KOI or an example</div>"
                    "<div class='step'><b>2</b>Choose a model</div><div class='step'><b>3</b>Press Predict</div></div>"
                    "<div class='lock'>The NASA label and the recorded model answers stay hidden until you predict.</div>"
                    "</div>", unsafe_allow_html=True)
            elif "error" in res:
                st.error(res["error"])
            elif res.get("replay") or res["prediction"] == res["recorded"]:
                is_replay = bool(res.get("replay"))
                p = res["recorded"] if is_replay else res["prediction"]
                ok = p == truth
                tag = ("<span class='tag replay'>SAVED REPLAY</span>" if is_replay
                       else "<span class='tag live'>LIVE INFERENCE</span>")
                probs = ""
                if not is_replay and res["proba"] is not None:
                    for i in np.argsort(res["proba"])[::-1]:
                        c, v = res["classes"][i], float(res["proba"][i])
                        probs += (f"<div class='pr'><span>{c.title()}</span><span class='bar'><i style='width:{v*100:.1f}%;"
                                  f"background:{CLASS_COLOR[c]}'></i></span><b>{pct(v)}</b></div>")
                    probs = f"<div class='eyebrow muted' style='margin-bottom:.2rem'>Class probabilities</div>{probs}"
                elif not is_replay:
                    probs = "<div class='note'>This pipeline does not provide class probabilities.</div>"
                verify = ("Read from results/final_test/test_predictions.csv. No model ran." if is_replay else
                          "<b>✓ Reproducibility check passed:</b> matches saved prediction.")
                st.markdown(
                    f"<div class='eyebrow muted'>{tag} &nbsp;{res['model']}</div>"
                    f"<div class='res-grid'><div class='res-main'>"
                    f"<div class='pred' style='color:{CLASS_COLOR[p]}'>{p}</div>"
                    f"<div class='nasa-row'>NASA archive: {pill(truth, True)}</div>"
                    f"<div class='verdict {'ok' if ok else 'bad'}'>{'✓ CORRECT' if ok else '✗ INCORRECT'}</div></div>"
                    f"<div class='probs'>{probs}</div></div><div class='verify'>{verify}</div>",
                    unsafe_allow_html=True)
                rec_all = preds_idx.loc[koi, D.CLASSIFIERS]
                if koi == "K07675.01" and (rec_all == "CANDIDATE").all() and truth == "FALSE POSITIVE":
                    st.markdown("<div class='callout'><b>All seven classifiers predicted Candidate, but NASA classified "
                                "this signal as False Positive.</b> This shows that models can share the same blind spots."
                                "</div>", unsafe_allow_html=True)
            else:
                st.error(f"VERIFICATION ERROR: the live {res['model']} prediction ({res['prediction']}) differs from "
                         f"the recorded final test prediction ({res['recorded']}). This result is not valid. "
                         "Use Saved Prediction Replay instead.")
                st.button("Use Saved Prediction Replay", on_click=go_replay, key="fallback2")

    with row2[1]:
        with st.container(border=True, key="reppanel"):
            st.markdown("<div class='panel-title'>How All 7 Models Predicted This KOI</div>"
                        "<div class='note' style='margin:0 0 .3rem'>These predictions were recorded during our final test. "
                        "Only Random Forest and Decision Tree can also run live.</div>", unsafe_allow_html=True)
            rec = preds_idx.loc[koi]
            # Keep answers hidden until a valid result exists (a live result that passed the reproducibility check, or a replay).
            revealed = res is not None and "error" not in res and (res.get("replay") or res["prediction"] == res["recorded"])
            chips = ""
            for c in D.CLASSIFIERS:
                p = rec[c]
                ok = p == truth
                if revealed:
                    body = (f"{pill(p).replace('pill', 'pill sm', 1)}"
                            f"<span class='mk' style='color:{CYAN if ok else CORAL}'>{'✓' if ok else '✗'}</span>")
                else:
                    body = "<span class='pill sm' style='background:rgba(141,151,173,.25);color:#8D97AD'>hidden</span>"
                chips += (f"<div class='chip{' live' if c in D.MODEL_PATHS else ''}'><div class='cn'>{c}</div>"
                          f"<div class='cr'>{body}</div></div>")
            st.markdown(f"<div class='rg'>{chips}</div>", unsafe_allow_html=True)

# ======================= View 2: model comparison =======================
with tab2:
    names = {"macro_f1": "Macro-F1", "accuracy": "Accuracy", "macro_precision": "Macro precision",
             "macro_recall": "Macro recall"}
    header(f"Final test · {len(preds):,} KOIs · run once", "Which Model Wins?",
           "Seven classifiers, one fair test. Higher is better.")
    L, R = st.columns([1, 2.15], gap="medium")
    with R:
        key = st.radio("Metric", list(names), format_func=names.get, horizontal=True, key="metric")
    teams = metrics[metrics["model"] != "Majority baseline"].sort_values(key, ascending=False)
    base = metrics[metrics["model"] == "Majority baseline"].iloc[0]
    best, second = teams.iloc[0], teams.iloc[1]
    with L:
        with st.container(border=True, key="cmpcard"):
            st.markdown(
                f"<div class='winner'><div class='eyebrow'>Highest {names[key].lower()}</div>"
                f"<div class='name'>{best['model']}</div><div class='big'>{best[key]:.3f}</div>"
                f"<div class='stat' style='margin-top:.6rem'><span>Lead over {second['model']}</span>"
                f"<b>+{best[key] - second[key]:.3f}</b></div>"
                + "".join(f"<div class='stat'><span>{n}</span><b>{best[k]:.3f}</b></div>" for k, n in names.items())
                + "</div>", unsafe_allow_html=True)
        st.markdown("<div class='callout'><b>The winner is not the only good choice.</b> A Decision Tree can be "
                    "read rule by rule. Logistic Regression is fast and easy to explain. The gray bar is a baseline "
                    "that always guesses the most common class.</div>", unsafe_allow_html=True)
    with R:
        labels = list(teams["model"]) + [" ", "Majority baseline"]
        vals = list(teams[key]) + [None, base[key]]
        colors = [AMBER if i == 0 else CYAN for i in range(len(teams))] + ["rgba(0,0,0,0)", "rgba(141,151,173,.55)"]
        fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h", marker=dict(color=colors, line=dict(width=0)),
                               text=[f"{v:.3f}" if v is not None else "" for v in vals], textposition="outside",
                               textfont=dict(size=18, color=CREAM), cliponaxis=False, width=0.66))
        fig.update_yaxes(autorange="reversed", tickfont=dict(size=19, color=CREAM))
        fig.update_xaxes(range=[0, 1.04], title=dict(text=f"{names[key]} on the final test set",
                                                     font=dict(size=14, color=MUTED)))
        fig.add_annotation(x=1.04, y="Majority baseline", text="baseline, not a team model", showarrow=False,
                           xanchor="right", font=dict(size=14, color=MUTED))
        st.plotly_chart(chart_style(fig, 415), width="stretch", config={"displayModeBar": False})
        st.caption("Read from results/final_test/metrics_summary.csv. Macro metrics average the three classes "
                   "equally. The final test is not rerun here.")

# ======================= View 3: feature importance =======================
HUMAN = {
    "koi_model_snr": ("Signal-to-noise", "How clearly the dip stands out from the noise."),
    "koi_dikco_msky": ("Centroid offset DIKCO", "How far the dip's light center (difference image) is from the star's catalog position (KIC), on the sky."),
    "koi_dicco_msky": ("Centroid offset DICCO", "How far the dip's light center (difference image) is from the star's own out-of-transit centroid, on the sky."),
    "koi_prad": ("Planet radius", ""), "koi_dor": ("Orbit size vs star size", ""),
    "koi_duration_err1": ("Transit length uncertainty", ""), "koi_srho_err2": ("Star density uncertainty", ""),
    "koi_count": ("Signals in the system", ""), "koi_time0bk_err1": ("Transit time uncertainty", ""),
    "koi_duration": ("Transit length", ""),
}
with tab3:
    try:
        imp, src = D.load_importance()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Feature importance file not available: {exc}")
        st.stop()
    header("Random Forest · permutation importance", "What Does the Model Look At?",
           "Shuffle one feature in validation data and measure how much the model's macro-F1 decreases.")
    L, R = st.columns([1.2, 1], gap="medium")
    top = imp.sort_values("rank").head(10)
    star = list(top["column"].head(3))
    with L:
        with st.container(border=True, key="featpanel"):
            t = top.iloc[::-1]
            texts = [f"{HUMAN.get(c, (c, ''))[0]}  <span style='font-size:12px;color:{MUTED}'>{c}</span>"
                     for c in t["column"]]
            fig = go.Figure(go.Bar(x=t["mean_importance"], y=list(range(len(t))), orientation="h",
                                   marker=dict(color=[AMBER if c in star else "rgba(95,208,196,.55)" for c in t["column"]]),
                                   text=[f"{v:.4f}" for v in t["mean_importance"]], textposition="outside",
                                   textfont=dict(size=14, color=SOFT), cliponaxis=False, width=0.68,
                                   hovertext=list(t["column"]), hoverinfo="text+x"))
            fig.update_yaxes(tickmode="array", tickvals=list(range(len(t))), ticktext=texts,
                             tickfont=dict(size=15, color=CREAM))
            fig.update_xaxes(range=[0, float(t["mean_importance"].max()) * 1.16],
                             title=dict(text="Drop in macro-F1 when shuffled", font=dict(size=14, color=MUTED)))
            st.plotly_chart(chart_style(fig, 400), width="stretch", config={"displayModeBar": False})
    with R:
        cards = ""
        for i, (_, r) in enumerate(top.head(3).iterrows(), 1):
            h, d = HUMAN.get(r["column"], (r["column"], ""))
            cards += (f"<div class='fc'><div class='rk'>{i}</div><div><div class='h'>{h}</div>"
                      f"<div class='t'>{r['column']}</div><div class='d'>{d}</div></div>"
                      f"<div class='s'>{r['mean_importance']:.4f}<small>macro-F1 drop</small></div></div>")
        st.markdown(cards, unsafe_allow_html=True)
        stable3 = bool((top.head(3)["worst_fold_rank"] <= 3).all())
        st.markdown("<div class='callout'><b>Why these matter:</b> a signal from a nearby star can look like a planet, "
                    "and a weak signal is hard to trust. NASA's own vetting checks these too. "
                    "<b>This shows what the model relies on, not what causes a planet.</b> "
                    + ("The top three ranks held in all five folds. Ranks below them were not stable." if stable3
                       else "Rankings varied between folds.") + "</div>", unsafe_allow_html=True)
    st.caption(f"Computed on development validation folds, from {src}.")

    with st.expander("Centroid sensitivity: 76 vs 56 features (development cross-validation, 5 grouped folds)"):
        c = D.load_centroid()
        c = c[c["configuration"].isin(["A", "B"]) & c["model"].isin(["Pruned tree", "Tuned forest"])].copy()
        c["model"] = c["model"].map({"Pruned tree": "Pruned Decision Tree", "Tuned forest": "Random Forest"})
        e1, e2 = st.columns([1.6, 1])
        with e1:
            fig = go.Figure()
            for cfg, color, nm in [("A", CYAN, "76 features"), ("B", AMBER, "56 features, no centroid offsets")]:
                s = c[c["configuration"] == cfg]
                fig.add_bar(x=s["model"], y=s["mean_validation_macro_f1"], name=nm, marker_color=color,
                            error_y=dict(type="data", array=s["std_validation_macro_f1"], color=CREAM),
                            text=[f"{v:.3f}" for v in s["mean_validation_macro_f1"]], textposition="outside",
                            textfont=dict(size=15, color=CREAM))
            fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.2, font=dict(size=14)))
            fig.update_yaxes(range=[0, 1], title=dict(text="Macro-F1", font=dict(size=13, color=MUTED)),
                             tickfont=dict(size=13))
            fig.update_xaxes(tickfont=dict(size=15))
            chart_style(fig, 230).update_layout(showlegend=True)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with e2:
            wide = c.pivot(index="model", columns="configuration", values="mean_validation_macro_f1")
            n_removed = int(c[c["configuration"] == "A"]["n_features"].iloc[0] - c[c["configuration"] == "B"]["n_features"].iloc[0])
            effect = "lowered macro-F1 for both models" if (wide["B"] < wide["A"]).all() else "changed macro-F1"
            st.markdown("<div class='callout'><b>Development cross-validation only. Not final test results.</b> "
                        f"Removing the {n_removed} provisional centroid-offset columns {effect}.</div>",
                        unsafe_allow_html=True)

st.markdown(S.FOOTER, unsafe_allow_html=True)

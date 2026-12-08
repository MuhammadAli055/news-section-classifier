"""
News Section Classifier - Streamlit web application.

Paste a news headline (and, ideally, a sentence of description) and the model
scores all 33 HuffPost sections.  The app only *loads* the saved scikit-learn
pipeline from ``artifacts/`` - nothing is trained when it starts - and all
prediction logic lives in ``src/predict.py`` so that the app, the tests and the
notebook share exactly one code path.

Run locally:   streamlit run app.py
"""
from __future__ import annotations

import html
import logging

import altair as alt
import pandas as pd
import streamlit as st

from src.predict import (EXAMPLES, HIGH_CONFIDENCE, LOW_CONFIDENCE, MAX_CHARS, ModelLoadError,
                         PredictionError, load_evaluation, load_metadata, load_pipeline, predict_text)

logger = logging.getLogger("news_classifier")

st.set_page_config(page_title="News Section Classifier", page_icon="📰", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- #
# Look and feel
# --------------------------------------------------------------------------- #
INK, PAPER, LINE, MUTED, ACCENT, STEEL = "#0E1A2B", "#F4F5F8", "#DCE0E8", "#566174", "#D9482B", "#9DB0CB"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700&display=swap');
:root { --ink: __INK__; --accent: __ACCENT__; --line: __LINE__; --muted: __MUTED__; }
.block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1200px; }
header[data-testid="stHeader"] { background: transparent; }

.masthead { background: var(--ink); border-radius: 16px; padding: 1.6rem 2rem 1.5rem; margin-bottom: 1.4rem; }
.masthead .kicker { font-family: 'Barlow Condensed','Arial Narrow',sans-serif; font-weight: 700; font-size: .95rem;
                    letter-spacing: .2em; text-transform: uppercase; color: #FF8A6B; }
.masthead .title { font-family: 'Barlow Condensed','Arial Narrow',sans-serif; font-weight: 700; color: #fff;
                   font-size: 2.7rem; line-height: 1.04; margin: .25rem 0 .55rem; letter-spacing: .01em; }
.masthead .sub { color: #C8D1E0; font-size: 1.04rem; max-width: 46rem; margin: 0; }

.step { font-family: 'Barlow Condensed','Arial Narrow',sans-serif; font-weight: 700; letter-spacing: .14em;
        text-transform: uppercase; font-size: .9rem; color: var(--muted); margin: .2rem 0 .35rem; }
.step b { color: var(--accent); }

.result-card { background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 1.25rem 1.5rem 1.2rem; }
.result-card .label { font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); font-weight: 600; }
.stamp { display: inline-block; margin: .65rem 0 .5rem; padding: .05em .55em .0em; border: 3px solid var(--accent);
         border-radius: 8px; color: var(--accent); background: rgba(217,72,43,.06); transform: rotate(-1.6deg);
         font-family: 'Barlow Condensed','Arial Narrow',sans-serif; font-weight: 700; font-size: 2.6rem;
         line-height: 1.12; letter-spacing: .06em; text-transform: uppercase; }
.conf-row { display: flex; align-items: baseline; gap: .6rem; margin-top: .35rem; }
.conf-num { font-family: 'Barlow Condensed','Arial Narrow',sans-serif; font-weight: 700; font-size: 2.1rem; color: var(--ink); }
.conf-text { color: var(--muted); font-size: .95rem; }
.conf-bar { height: 8px; border-radius: 99px; background: #E8EBF1; margin: .35rem 0 .2rem; overflow: hidden; }
.conf-fill { height: 100%; border-radius: 99px; background: var(--accent); }
.hint { background: #fff; border: 1px dashed #B9C1D0; border-radius: 16px; padding: 1.3rem 1.5rem; color: var(--muted); }
.hint ol { margin: .4rem 0 0 1.1rem; padding: 0; }
.hint li { margin: .3rem 0; }
.runner { color: var(--muted); font-size: .92rem; margin-top: .6rem; }
.small-note { color: var(--muted); font-size: .85rem; }
section[data-testid="stSidebar"] h3 { font-family: 'Barlow Condensed','Arial Narrow',sans-serif; letter-spacing: .08em;
                                      text-transform: uppercase; font-size: 1.15rem; }
.side-metrics { display: flex; gap: .5rem; margin: .4rem 0 .6rem; }
.side-metrics div { flex: 1; background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: .45rem .55rem; text-align: center; }
.side-metrics b { display: block; font-family: 'Barlow Condensed','Arial Narrow',sans-serif; font-size: 1.45rem; color: var(--ink); }
.side-metrics span { font-size: .72rem; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }
</style>
""".replace("__INK__", INK).replace("__ACCENT__", ACCENT).replace("__LINE__", LINE).replace("__MUTED__", MUTED)

st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached resources (loaded once per server process - never retrained)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading the trained model ...")
def get_pipeline():
    return load_pipeline()


@st.cache_data(show_spinner=False)
def get_metadata():
    return load_metadata()


@st.cache_data(show_spinner=False)
def get_evaluation():
    return load_evaluation()


try:
    pipeline = get_pipeline()
except ModelLoadError as err:
    st.error(f"**The model could not be loaded.** {err}")
    st.stop()

meta = get_metadata()
evaluation = get_evaluation()
n_sections = len(pipeline.classes_)


# --------------------------------------------------------------------------- #
# Session state and callbacks
# --------------------------------------------------------------------------- #
st.session_state.setdefault("news_text", "")
st.session_state.setdefault("result", None)


def _load_example():
    choice = st.session_state.get("example_choice")
    if choice:
        st.session_state["news_text"] = EXAMPLES[choice]
        st.session_state["autorun"] = True


def _clear():
    st.session_state["news_text"] = ""
    st.session_state["example_choice"] = None
    st.session_state["result"] = None


def classify(text: str) -> None:
    """Run the saved pipeline and remember the outcome (or a friendly error)."""
    try:
        prediction = predict_text(text, pipeline)
        st.session_state["result"] = {"text": text.strip(), "prediction": prediction, "error": None}
    except PredictionError as err:
        st.session_state["result"] = {"text": text.strip(), "prediction": None, "error": ("warning", str(err))}
    except Exception:  # noqa: BLE001 - never show a stack trace to the user
        logger.exception("prediction failed")
        st.session_state["result"] = {"text": text.strip(), "prediction": None,
                                      "error": ("error", "Something went wrong while classifying this text. "
                                                         "Please try again with a different headline.")}


# --------------------------------------------------------------------------- #
# Sidebar: what the model is, how it was tested
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### About the model")
    model_name = meta.get("model_name", "scikit-learn pipeline")
    st.markdown(f"**{html.escape(model_name)}** with word + character TF-IDF features, trained on "
                f"{meta.get('data', {}).get('train_size', '8,000'):,} HuffPost articles.")
    metrics = meta.get("test_metrics", {})
    if metrics:
        st.markdown(
            "<div class='side-metrics'>"
            f"<div><b>{metrics['accuracy']:.1%}</b><span>accuracy</span></div>"
            f"<div><b>{metrics['f1_macro']:.2f}</b><span>macro F1</span></div>"
            f"<div><b>{metrics['top3_accuracy']:.0%}</b><span>top-3</span></div></div>"
            f"<p class='small-note'>Measured on {meta.get('data', {}).get('test_size', 2000):,} held-out test articles "
            f"across {n_sections} sections. Guessing would give about {1 / n_sections:.0%}.</p>",
            unsafe_allow_html=True)

    st.markdown("### How it works")
    st.markdown("1. Your text is cleaned with the same code used in training.\n"
                "2. TF-IDF turns words and letter patterns into numbers.\n"
                f"3. The classifier scores all {n_sections} sections.\n"
                "4. Calibration turns the scores into probabilities.")

    cal = evaluation.get("confidence_calibration", {})
    if cal.get("accuracy"):
        st.markdown("### Reading the confidence")
        st.markdown(f"Confidence is a *calibrated* probability. On the test set, predictions with "
                    f"80 % confidence or more were right **{cal['accuracy'][-1]:.1%}** of the time "
                    f"({cal['articles'][-1]} of {meta.get('data', {}).get('test_size', 2000):,} articles).")

    st.markdown("### Good to know")
    st.markdown("- English text only; trained on HuffPost articles from 2012–2022.\n"
                "- Sections overlap (e.g. *Parenting* and *Wellness*), so a close runner-up is normal.\n"
                "- Very short texts are less reliable - add a sentence of description.")
    st.caption("Data: News Category Dataset v3, R. Misra (2022).")


# --------------------------------------------------------------------------- #
# Main page
# --------------------------------------------------------------------------- #
st.markdown(
    "<div class='masthead'><div class='kicker'>NLP · Multiclass text classification</div>"
    "<div class='title'>Which section does this story belong to?</div>"
    f"<p class='sub'>Paste a news headline and, if you have it, a sentence or two of description. "
    f"The model scores {n_sections} newsroom sections and shows how confident it is.</p></div>",
    unsafe_allow_html=True)

left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown("<div class='step'><b>1</b> &nbsp;Paste a story</div>", unsafe_allow_html=True)
    text = st.text_area("News headline and/or short description", key="news_text", height=190, max_chars=MAX_CHARS,
                        placeholder="e.g. Senate passes bipartisan bill to keep federal agencies funded through winter. "
                                    "Lawmakers from both parties voted late on Thursday ...",
                        label_visibility="collapsed")
    st.caption(f"{len(text.split())} words")

    st.markdown("<div class='step'><b>2</b> &nbsp;Or try an example</div>", unsafe_allow_html=True)
    st.pills("Try an example", list(EXAMPLES), key="example_choice", on_change=_load_example,
             label_visibility="collapsed")

    st.markdown("<div class='step'><b>3</b> &nbsp;Classify</div>", unsafe_allow_html=True)
    b1, b2, _ = st.columns([1.2, 0.8, 1.6])
    classify_clicked = b1.button("Classify story", type="primary", width="stretch")
    b2.button("Clear", on_click=_clear, width="stretch")

if st.session_state.pop("autorun", False) or classify_clicked:
    classify(st.session_state["news_text"])


def top_sections_chart(prediction, k: int = 5) -> alt.Chart:
    data = pd.DataFrame(prediction.top(k), columns=["section", "probability"])
    data["is_top"] = [i == 0 for i in range(len(data))]
    base = alt.Chart(data).encode(
        y=alt.Y("section:N", sort=alt.EncodingSortField("probability", order="descending"), title=None,
                axis=alt.Axis(labelFontSize=13, labelLimit=190, ticks=False, domain=False, labelColor=INK)),
        x=alt.X("probability:Q", title=None, axis=None,
                scale=alt.Scale(domain=[0, max(0.1, min(1.0, float(data["probability"].max()) * 1.3))])))
    bars = base.mark_bar(cornerRadiusEnd=5, height=24).encode(
        color=alt.condition(alt.datum.is_top, alt.value(ACCENT), alt.value(STEEL)))
    labels = base.mark_text(align="left", dx=7, fontSize=13, fontWeight=600, color=INK).encode(
        text=alt.Text("probability:Q", format=".0%"))
    return (bars + labels).properties(height=42 * len(data)).configure_view(stroke=None)


with right:
    st.markdown("<div class='step'><b>→</b> &nbsp;Result</div>", unsafe_allow_html=True)
    result = st.session_state.get("result")

    if result is None:
        st.markdown("<div class='hint'><b>Your result will appear here.</b><ol>"
                    "<li>Paste a headline (and a sentence of description) or pick an example.</li>"
                    "<li>Press <i>Classify story</i>.</li>"
                    "<li>Read the predicted section, the confidence and the runner-up sections.</li></ol></div>",
                    unsafe_allow_html=True)
    elif result["error"] is not None:
        level, message = result["error"]
        (st.warning if level == "warning" else st.error)(message)
    else:
        prediction = result["prediction"]
        if result["text"] != st.session_state["news_text"].strip():
            st.info("The text was edited after the last classification - press **Classify story** to update.")
        level_text = {"high": "high confidence", "moderate": "moderate confidence", "low": "low confidence"}[prediction.confidence_level]
        st.markdown(
            "<div class='result-card'><div class='label'>Predicted section</div>"
            f"<div class='stamp'>{html.escape(prediction.label)}</div>"
            f"<div class='conf-row'><span class='conf-num'>{prediction.confidence:.0%}</span>"
            f"<span class='conf-text'>{level_text}</span></div>"
            f"<div class='conf-bar'><div class='conf-fill' style='width:{prediction.confidence * 100:.1f}%'></div></div>"
            "</div>", unsafe_allow_html=True)
        for note in prediction.warnings:
            st.warning(note)

        st.markdown("<div class='runner'>Most likely sections</div>", unsafe_allow_html=True)
        st.altair_chart(top_sections_chart(prediction), width="stretch")

        with st.expander(f"All {n_sections} sections"):
            table = pd.DataFrame(prediction.ranking, columns=["Section", "Probability"])
            table["Probability (%)"] = table.pop("Probability") * 100
            st.dataframe(table, hide_index=True, width="stretch", height=320,
                         column_config={"Probability (%)": st.column_config.ProgressColumn(
                             "Probability", format="%.1f%%", min_value=0, max_value=100)})
            st.caption(f"Probabilities add up to 100 %. LOW < {LOW_CONFIDENCE:.0%} ≤ MODERATE < {HIGH_CONFIDENCE:.0%} ≤ HIGH.")

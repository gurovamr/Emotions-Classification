"""Local CPU demo for the frozen emotion classifiers."""

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from src.final_models import CHECKPOINTS, load_classical_classifier
from src.inference import load_classifier
from src.robustness_data import OUTPUT, sha256

MODELS = ("t14", "t00", "bigru", "tfidf")
DISPLAY_NAMES = {
    "t14": "Optimized Transformer (T14)",
    "t00": "Original Transformer (T00)",
    "bigru": "Recurrent model (BiGRU)",
    "tfidf": "Baseline (TF-IDF + logistic regression)",
    "robust": "Robustness-adjusted Transformer",
}
MAX_INPUT = 5000


@st.cache_resource(show_spinner=False)
def classifier(checkpoint: Path | None, temperature=None, expected_hash=None,
               modified_ns=None):
    if checkpoint is None:
        return load_classical_classifier()
    if expected_hash and sha256(checkpoint) != expected_hash:
        raise ValueError("Checkpoint hash differs from the selected run.")
    return load_classifier(checkpoint, temperature=temperature, detailed=True)


def robustness_selection():
    results_dir = Path(os.environ.get("EMOTION_ROBUSTNESS_RESULTS", OUTPUT))
    try:
        selection = json.loads((results_dir / "selection.json").read_text(encoding="utf-8"))
        candidate = selection["selected"]
        if candidate == "T14":
            return selection, None, "The robustness experiment retained original T14."
        if candidate not in {"T18A", "T18B", "T18C", "T18D"}:
            raise ValueError("Unknown selected model")
        path = results_dir / candidate / "best.pt"
        if not path.is_file():
            return selection, None, "The selected robustness checkpoint is missing."
        return selection, path, None
    except FileNotFoundError:
        return {}, None, "Robustness results will appear after the local experiments are aggregated."
    except (OSError, ValueError, KeyError, TypeError):
        return {}, None, "The local robustness selection could not be read."


def show_prediction(model_id, sentence, *, selection=None, adjusted=None):
    selection = selection or {}
    st.subheader(DISPLAY_NAMES[model_id])
    try:
        path = adjusted if model_id == "robust" else CHECKPOINTS.get(model_id)
        stamp = path.stat().st_mtime_ns if path else None
        expected_hash = selection.get("checkpoint_sha256") if model_id == "robust" else None
        classify = classifier(path, None, expected_hash, stamp)
        result = classify(sentence)
    except FileNotFoundError as exc:
        st.warning(f"Required local file is missing. {exc.filename or exc}")
        return
    except (OSError, ValueError, RuntimeError, ConnectionError) as exc:
        st.warning(f"Could not load or run this model. {exc}")
        return
    st.metric("Predicted emotion", result["emotion"].title())
    confidence = pd.DataFrame(
        result["probabilities"].items(), columns=["Emotion", "Model confidence"]
    ).sort_values("Model confidence", ascending=False)
    st.bar_chart(confidence, x="Emotion", y="Model confidence", horizontal=True, sort=True,
                 height=240)


def main():
    st.set_page_config(page_title="Emotion classification", layout="wide")
    st.title("Emotion classification")
    selection, adjusted, _ = robustness_selection()
    controls, results = st.columns([2, 3], gap="large")
    with controls:
        models = (*MODELS, "robust") if adjusted else MODELS
        names = dict(DISPLAY_NAMES)
        if adjusted:
            names["robust"] = f"Robustness-adjusted Transformer ({selection['selected']})"
        model_id = st.selectbox("Model", models, format_func=names.__getitem__)
        sentence = st.text_area("English text", max_chars=MAX_INPUT).strip()
        submitted = st.button("Classify", type="primary")
        if submitted and not sentence:
            st.warning("Enter an English sentence to classify.")
    with results:
        if not submitted or not sentence:
            return
        with st.spinner("Classifying..."):
            show_prediction(model_id, sentence, selection=selection, adjusted=adjusted)


if __name__ == "__main__":
    main()

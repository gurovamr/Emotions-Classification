"""Local CPU demo for the frozen emotion classifiers."""

import json
import os
from pathlib import Path
import re

import pandas as pd
import streamlit as st

from src.final_models import CHECKPOINTS, ROOT, load_classical_classifier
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
ARCHITECTURES = {
    "t14": "Transformer encoder with the validation-selected T14 configuration.",
    "t00": "Original Transformer encoder with self-attention and positional encodings.",
    "bigru": "Bidirectional GRU with learned word embeddings.",
    "tfidf": "TF-IDF unigrams with multinomial logistic regression.",
    "robust": "T14 continued training selected on robustness development.",
}
EXAMPLES = {
    "Sadness": "I feel empty since my friend moved away.",
    "Joy": "I am thrilled that we finally finished the project!",
    "Love": "I adore you and feel lucky to have you in my life.",
    "Anger": "I am furious that they broke their promise again.",
    "Fear": "I am scared to walk home alone in the dark.",
    "Surprise": "I never expected to see you here!",
}
ROBUSTNESS_EXAMPLES = {
    "Negation": "I am not happy with the result and feel disappointed.",
    "Mixed emotions": "I was hurt by her criticism but I was grateful for her support.",
    "Neutral": "The library has a side entrance.",
}
CLAUSE_BOUNDARY = re.compile(
    r"(?<=[.!?;])\s+|,\s*(?=(?:but|however|although|even though)\b)"
    r"|\s+(?=(?:but|however)\s+(?:i|you|he|she|it|we|they)\s+)",
    re.IGNORECASE,
)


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


def show_prediction(model_id, sentence, metrics, *, details=False, calibrated=False,
                    selection=None, adjusted=None):
    selection = selection or {}
    st.subheader(DISPLAY_NAMES[model_id])
    st.caption(ARCHITECTURES[model_id])
    if model_id in metrics:
        test = metrics[model_id]["test"]
        st.caption(f"Held-out accuracy {test['accuracy']:.2%} · Macro F1 {test['macro_f1']:.2%} "
                   f"· Weighted F1 {test['weighted_f1']:.2%}")
    try:
        path = adjusted if model_id == "robust" else CHECKPOINTS.get(model_id)
        stamp = path.stat().st_mtime_ns if path else None
        temperature_key = {"t14": "original_temperature", "robust": "temperature"}.get(model_id)
        hash_key = {"t14": "source_sha256", "robust": "checkpoint_sha256"}.get(model_id)
        classify = classifier(path, selection.get(temperature_key) if calibrated else None,
                              selection.get(hash_key) if calibrated or model_id == "robust" else None, stamp)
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
    if "calibrated_probabilities" in result:
        confidence["Calibrated confidence"] = confidence["Emotion"].map(result["calibrated_probabilities"])
    st.bar_chart(confidence, x="Emotion", y="Model confidence", horizontal=True, sort=True,
                 height=240)
    with st.expander("Exact confidence scores"):
        st.dataframe(
            confidence, hide_index=True,
            column_config={name: st.column_config.NumberColumn(format="percent")
                           for name in confidence.columns if name != "Emotion"},
        )
    if details or (model_id in ("t14", "robust") and selection):
        st.write("Top three alternative classes")
        st.dataframe(confidence.iloc[1:4], hide_index=True,
                     column_config={name: st.column_config.NumberColumn(format="percent")
                                    for name in confidence.columns if name != "Emotion"})
        if "tokenization" in result:
            token_info = result["tokenization"]
            st.caption(f"{token_info['unknown_count']} unknown tokens · "
                       f"{token_info['truncated']} tokens omitted after the length limit")
            with st.expander("Tokenization"):
                st.dataframe(pd.DataFrame({"Token": token_info["tokens"], "ID": token_info["ids"]}),
                             hide_index=True)
    if details:
        clauses = [piece.strip() for piece in CLAUSE_BOUNDARY.split(sentence) if piece.strip()]
        if len(clauses) > 1:
            st.write("Clause predictions")
            rows = []
            for clause in clauses:
                predicted = classify(clause)
                rows.append({"Clause": clause, "Predicted emotion": predicted["emotion"],
                             **predicted["probabilities"]})
            st.dataframe(pd.DataFrame(rows), hide_index=True,
                         column_config={name: st.column_config.NumberColumn(format="percent")
                                        for name in result["probabilities"]})
        else:
            st.caption("The clause splitter kept this as one segment.")


def main():
    st.set_page_config(page_title="Emotion classification", layout="wide")
    st.title("Emotion classification")
    st.write("Compare CPU-based classifiers that assign English text to one of six emotions.")
    selection, adjusted, availability = robustness_selection()
    controls, results = st.columns([2, 3], gap="large")
    with controls:
        with st.expander("Example sentences"):
            for emotion, example in EXAMPLES.items():
                st.markdown(f"**{emotion}** · {example}")
        with st.expander("Negation, mixed emotions and neutral examples"):
            for category, example in ROBUSTNESS_EXAMPLES.items():
                st.markdown(f"**{category}** · {example}")
        models = (*MODELS, "robust") if adjusted else MODELS
        model_id = st.selectbox("Model", models, format_func=DISPLAY_NAMES.__getitem__)
        compare = st.checkbox("Compare all four models")
        compare_robust = st.checkbox("Compare T14 and the robustness-adjusted model", disabled=not adjusted)
        if availability:
            st.caption(availability)
        calibrated = st.checkbox("Show validation-calibrated Transformer confidence",
                                 disabled=not selection.get("original_temperature"))
        details = st.checkbox("Show detailed text analysis")
        sentence = st.text_area("English text", max_chars=MAX_INPUT).strip()
        submitted = st.button("Classify", type="primary")
        if submitted and not sentence:
            st.warning("Enter an English sentence to classify.")
        st.caption("Neural models read up to 64 whitespace-separated tokens and map unfamiliar words "
                   "to an unknown token. TF-IDF ignores terms outside its vocabulary.")
    with results:
        if not submitted or not sentence:
            st.info("Classification results will appear here.")
            return
        path = ROOT / "results/final_evaluation/metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8"))["runs"] if path.is_file() else {}
        with st.spinner("Classifying on CPU"):
            options = dict(details=details, calibrated=calibrated, selection=selection, adjusted=adjusted)
            keys = MODELS if compare else (model_id,)
            if compare_robust and adjusted:
                keys = (*MODELS, "robust") if compare else ("t14", "robust")
            if keys == ("t14", "robust"):
                for column, key in zip(st.columns(2), keys):
                    with column:
                        show_prediction(key, sentence, metrics, **options)
            elif len(keys) > 1:
                tabs = st.tabs([DISPLAY_NAMES[key] for key in keys])
                for tab, key in zip(tabs, keys):
                    with tab:
                        show_prediction(key, sentence, metrics, **options)
            else:
                show_prediction(model_id, sentence, metrics, **options)
        st.caption("Each full text or clause receives one of six labels. The models cannot estimate "
                   "simultaneous emotions independently. Neutral text and sarcasm can receive confident labels.")


if __name__ == "__main__":
    main()

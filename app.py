"""Local CPU demo for the frozen emotion classifiers."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.final_models import CHECKPOINTS, ROOT, load_classical_classifier
from src.inference import load_classifier

MODELS = ("t14", "t00", "bigru", "tfidf")
DISPLAY_NAMES = {
    "t14": "Optimized Transformer (T14)",
    "t00": "Original Transformer (T00)",
    "bigru": "Recurrent model (BiGRU)",
    "tfidf": "Baseline (TF-IDF + logistic regression)",
}
MAX_INPUT = 5000
ARCHITECTURES = {
    "t14": "Transformer encoder with the validation-selected T14 configuration.",
    "t00": "Original Transformer encoder with self-attention and positional encodings.",
    "bigru": "Bidirectional GRU with learned word embeddings.",
    "tfidf": "TF-IDF unigrams with multinomial logistic regression.",
}
EXAMPLES = {
    "Sadness": "I feel empty since my friend moved away.",
    "Joy": "I am thrilled that we finally finished the project!",
    "Love": "I adore you and feel lucky to have you in my life.",
    "Anger": "I am furious that they broke their promise again.",
    "Fear": "I am scared to walk home alone in the dark.",
    "Surprise": "I never expected to see you here!",
}


@st.cache_resource(show_spinner=False)
def classifier(checkpoint: Path | None):
    if checkpoint is None:
        return load_classical_classifier()
    return load_classifier(checkpoint)


def show_prediction(model_id, sentence, metrics):
    st.subheader(DISPLAY_NAMES[model_id])
    st.caption(ARCHITECTURES[model_id])
    if model_id in metrics:
        test = metrics[model_id]["test"]
        st.caption(f"Held-out accuracy {test['accuracy']:.2%} · Macro F1 {test['macro_f1']:.2%} "
                   f"· Weighted F1 {test['weighted_f1']:.2%}")
    try:
        result = classifier(CHECKPOINTS.get(model_id))(sentence)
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
    with st.expander("Exact confidence scores"):
        st.dataframe(
            confidence, hide_index=True,
            column_config={"Model confidence": st.column_config.NumberColumn(format="percent")},
        )


def main():
    st.set_page_config(page_title="Emotion classification", layout="wide")
    st.title("Emotion classification")
    st.write("Compare four CPU-based classifiers that assign English text to one of six emotions.")
    controls, results = st.columns([2, 3], gap="large")
    with controls:
        with st.expander("Example sentences"):
            for emotion, example in EXAMPLES.items():
                st.markdown(f"**{emotion}** · {example}")
        model_id = st.selectbox("Model", MODELS, format_func=DISPLAY_NAMES.__getitem__)
        compare = st.checkbox("Compare all four models")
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
            if compare:
                tabs = st.tabs([DISPLAY_NAMES[key] for key in MODELS])
                for tab, key in zip(tabs, MODELS):
                    with tab:
                        show_prediction(key, sentence, metrics)
            else:
                show_prediction(model_id, sentence, metrics)
        st.caption("Confidence scores are model outputs. The six-category classifiers handle neutral text, "
                   "mixed emotions, sarcasm and other languages unreliably.")


if __name__ == "__main__":
    main()

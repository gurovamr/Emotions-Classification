"""Frozen model locations and the training-only classical baseline."""

from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.emotion_data import DATASET_CONFIG, DATASET_ID, DATASET_REVISION, SEED

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = {
    "majority": "Majority",
    "tfidf": "TF-IDF + logistic regression",
    "bigru": "BiGRU",
    "t00": "Transformer T00",
    "t14": "Transformer T14",
}
CHECKPOINTS = {
    "bigru": ROOT / "results/bigru/best.pt",
    "t00": ROOT / "results/transformer/best.pt",
    "t14": ROOT / "results/transformer_optimization/T14/best.pt",
    "t14_43": ROOT / "results/reproducibility/T14/seed_43/best.pt",
    "t14_44": ROOT / "results/reproducibility/T14/seed_44/best.pt",
}


def fit_classical(train):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=2)),
        ("classifier", LogisticRegression(C=2.0, solver="lbfgs", max_iter=1000, random_state=SEED)),
    ])
    return pipeline.fit(train["text"], train["label"])


def load_classical_classifier():
    from datasets import load_dataset

    train = load_dataset(DATASET_ID, DATASET_CONFIG, revision=DATASET_REVISION, split="train")
    labels = train.features["label"].names
    model = fit_classical(train)

    def classify(text):
        probabilities = model.predict_proba([text])[0]
        return {
            "emotion": labels[model.classes_[probabilities.argmax()]],
            "probabilities": {
                labels[index]: float(probability)
                for index, probability in zip(model.classes_, probabilities)
            },
        }

    return classify

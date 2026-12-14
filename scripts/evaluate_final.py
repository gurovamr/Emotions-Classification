"""Run the frozen held-out evaluation from the repository root."""

import json
from statistics import mean, stdev

import numpy as np
import torch
from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix

from src.emotion_data import DATASET_REVISION, load_emotion_splits
from src.evaluation import classification_metrics
from src.final_models import CHECKPOINTS, MODEL_NAMES, ROOT, fit_classical
from src.inference import predict_neural_split

OUTPUT = ROOT / "results/final_evaluation"
METRICS = ("accuracy", "macro_f1", "weighted_f1")


def evaluate():
    """Evaluate the final models on the held-out test set."""
    torch.set_num_threads(min(4, torch.get_num_threads()))
    for checkpoint in CHECKPOINTS.values():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    splits = load_emotion_splits()
    train = splits["train"]
    validation, test = splits["validation"], splits["test"]
    if (len(train), len(validation), len(test)) != (16000, 2000, 2000):
        raise ValueError("Unexpected official split sizes")
    labels = train.features["label"].names
    classical = fit_classical(train)
    majority = DummyClassifier(strategy="most_frequent").fit(
        np.zeros((len(train), 1)), train["label"]
    )
    runs = {}
    for model_id in (*MODEL_NAMES, "t14_43", "t14_44"):
        run = {}
        for split_name, split in (("validation", validation), ("test", test)):
            truth = np.asarray(split["label"])
            if model_id == "majority":
                predictions = majority.predict(np.zeros((len(split), 1)))
            elif model_id == "tfidf":
                probabilities = classical.predict_proba(split["text"])
                if not np.allclose(probabilities.sum(axis=1), 1):
                    raise ValueError("Invalid classical probabilities")
                predictions = classical.classes_[probabilities.argmax(axis=1)]
            else:
                predictions = np.asarray(predict_neural_split(CHECKPOINTS[model_id], split, labels))
            metrics = classification_metrics(truth, predictions, labels)
            confusion = confusion_matrix(truth, predictions, labels=range(len(labels)))
            metrics["confusion"] = confusion.tolist()
            metrics["incorrect"] = int(np.count_nonzero(truth != predictions))
            if split_name == "test" and model_id in MODEL_NAMES and model_id != "majority":
                pairs = sorted(
                    ((i, j) for i, j in np.ndindex(confusion.shape) if i != j and confusion[i, j]),
                    key=lambda pair: -confusion[pair],
                )
                metrics["examples"] = []
                for actual, predicted in pairs[:3]:
                    index = int(np.flatnonzero((truth == actual) & (predictions == predicted))[0])
                    metrics["examples"].append({
                        "index": index, "text": split[index]["text"],
                        "actual": labels[actual], "predicted": labels[predicted],
                        "pair_count": int(confusion[actual, predicted]),
                    })
            run[split_name] = metrics
        runs[model_id] = run
        print(f"{model_id}: test macro F1 {run['test']['macro_f1']:.4f}", flush=True)
    seeds = {42: "t14", 43: "t14_43", 44: "t14_44"}
    seed_summary = {}
    for metric in METRICS:
        scores = [runs[model_id]["test"][metric] for model_id in seeds.values()]
        seed_summary[metric] = {"mean": mean(scores), "sample_sd": stdev(scores)}
    return {
        "revision": DATASET_REVISION, "labels": labels, "test_examples": len(test),
        "runs": runs, "t14_seeds": seeds, "t14_test_summary": seed_summary,
    }


def main():
    results = evaluate()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    from scripts.plot_final_evaluation import plot_results

    plot_results(results, OUTPUT / "figures")


if __name__ == "__main__":
    main()

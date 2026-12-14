"""Export presentation figures from the pinned training data and validation reports."""

from pathlib import Path
import sys
from argparse import ArgumentParser

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from summarize_transformer_experiments import ROOT, RUNS, REFERENCE, read_json, summarize

sys.path.insert(0, str(ROOT))
from src.emotion_data import load_emotion_splits

BLUE, TEAL, ORANGE, GREY = "#2f5ea5", "#008476", "#b6531b", "#66788a"
OUTPUT = ROOT / "results" / "presentation_figures"
METRICS = ("accuracy", "macro_f1", "weighted_f1")
METRIC_NAMES = ("Accuracy", "Macro F1", "Weighted F1")


def save(fig, filename):
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{filename}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def grouped_metrics(models, title, filename, colors):
    """Create grouped bar plots for model validation metrics."""
    fig, ax = plt.subplots(figsize=(9, 4.7))
    x = np.arange(len(METRICS))
    width = .76 / len(models)
    for index, (name, report) in enumerate(models.items()):
        bars = ax.bar(x + (index - (len(models) - 1) / 2) * width,
                      [report["metrics"][key] for key in METRICS], width,
                      label=name, color=colors[index])
        ax.bar_label(bars, fmt=lambda value: f"{value:.2%}", fontsize=8, padding=3)
    ax.set(title=title, ylabel="Validation score", xticks=x, xticklabels=METRIC_NAMES, ylim=(0, 1.08))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower center", ncols=len(models), fontsize=9)
    save(fig, filename)


def sensitivity(runs, ids, key, xlabel, title, filename, log=False):
    """Plot the sensitivity of the macro F1 score to a hyperparameter."""
    points = sorted((runs[id_] for id_ in ids if id_ in runs), key=lambda row: row[key])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([row[key] for row in points], [row["macro_f1"] for row in points], "o-", color=BLUE)
    for row in points:
        ax.annotate(row["experiment_id"], (row[key], row["macro_f1"]),
                    xytext=(4, 6), textcoords="offset points")
    if log:
        ax.set_xscale("log")
    ax.set(title=title, xlabel=xlabel, ylabel="Validation macro F1")
    ax.margins(x=.12, y=.25)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, filename)


def annotate_points(ax, points):
    """Annotate points on a scatter plot to avoid overlapping labels."""
    placed = []
    for x, y, label in sorted(points, key=lambda point: (point[1], point[0])):
        position = ax.transData.transform((x, y))
        for offset in ((5, 5), (5, -15), (18, 13), (-26, 13), (-26, -16), (24, -24), (-35, 25)):
            proposed = position + np.array(offset) * ax.figure.dpi / 72
            if all(abs(proposed[0] - px) > 28 or abs(proposed[1] - py) > 15 for px, py in placed):
                break
        placed.append(proposed)
        ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", fontsize=9)


def cost_plot(runs, key, scale, xlabel, title, filename):
    """Plot the cost function against the validation macro F1 score."""
    fig, ax = plt.subplots(figsize=(9, 5))
    points = []
    for row in runs.values():
        x, y = row[key] / scale, row["macro_f1"]
        ax.scatter(x, y, color=(GREY, BLUE, ORANGE)[row["round"]], s=44)
        points.append((x, y, row["experiment_id"]))
    ax.set(title=title, xlabel=xlabel, ylabel="Validation macro F1")
    ax.margins(x=.12, y=.18)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.canvas.draw()
    annotate_points(ax, points)
    save(fig, filename)


def architecture_diagrams():
    """Generate diagrams illustrating the model architectures."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set(xlim=(0, 3), ylim=(0, 6))
    ax.axis("off")
    layouts = [
        ("TF-IDF + logistic regression", ("Input text", "TF-IDF features", "Logistic regression", "Six class scores")),
        ("BiGRU", ("Input tokens", "Word embeddings", "Bidirectional GRU",
                   "Masked mean pooling", "Dropout + linear classifier")),
        ("Transformer", ("Input tokens", "Token + learned position embeddings",
                         "2 × encoder block\nMasked self-attention + FFN",
                         "Masked mean pooling", "Dropout + linear classifier")),
    ]
    for i, (title, blocks) in enumerate(layouts):
        x = i + .5
        color = (GREY, TEAL, BLUE)[i]
        ax.text(x, 5.55, title, ha="center", weight="bold", color=color, fontsize=13)
        ys = np.linspace(4.8, .75, len(blocks))
        for start, end in zip(ys, ys[1:]):
            ax.annotate("", (x, end + .28), (x, start - .28),
                        arrowprops={"arrowstyle": "->", "color": color})
        for y, block in zip(ys, blocks):
            ax.text(x, y, block, ha="center", va="center",
                    bbox={"boxstyle": "round,pad=.55", "fc": "white", "ec": color})
    fig.suptitle("Model architectures", fontsize=17, weight="bold")
    save(fig, "12_model_architectures")


def main():
    global OUTPUT
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    OUTPUT = parser.parse_args().output_dir
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 15,
        "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.grid": True, "grid.alpha": .2,
        "figure.constrained_layout.use": True, "pdf.fonttype": 42,
    })
    runs = {row["experiment_id"]: row for row in summarize() if row["status"] == "completed"}
    best_id = next(iter(runs))
    original = read_json(REFERENCE)
    best = original if best_id == "T00" else read_json(RUNS / best_id / "validation.json")
    bigru = read_json(ROOT / "results" / "bigru" / "validation.json")
    baseline = next(row for row in read_json(ROOT / "results" / "baseline_validation.json")["models"]
                    if row["model"] == "TF-IDF + logistic regression")
    models = {"TF-IDF + LR": baseline, "BiGRU": bigru, "Transformer T00": original}
    if best_id != "T00":
        models[f"Transformer {best_id}"] = best
    labels = original["label_order"]

    train = load_emotion_splits()["train"]
    assert train.features["label"].names == labels
    counts = np.bincount(train["label"], minlength=len(labels))
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(labels, counts, color=BLUE)
    ax.bar_label(bars, fmt=lambda value: f"{value:,.0f}", padding=3)
    ax.set(title="Emotion labels in the training split", ylabel="Training examples")
    ax.margins(y=.15)
    save(fig, "01_training_class_distribution")
    grouped_metrics(models, "Overall model comparison", "02_overall_validation", (GREY, TEAL, BLUE, ORANGE))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, report, color in (("BiGRU", bigru, TEAL), ("Transformer T00", original, BLUE)):
        history = report["history"]
        epochs = [row["epoch"] for row in history]
        for key, linestyle in (("train_loss", "--"), ("validation_loss", "-")):
            axes[0].plot(epochs, [row[key] for row in history], color=color, linestyle=linestyle,
                         label=f"{name} {'train' if key == 'train_loss' else 'validation'}")
        axes[1].plot(epochs, [row["validation_macro_f1"] for row in history], color=color, label=name)
        selected = next(row for row in history if row["epoch"] == report["best_epoch"])
        axes[1].scatter(selected["epoch"], selected["validation_macro_f1"], color=color, zorder=3)
    axes[0].set(title="Training and validation loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Validation macro F1 by epoch", xlabel="Epoch", ylabel="Macro F1")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.legend(fontsize=9)
    save(fig, "03_original_training_curves")

    ordered = list(reversed(runs.values()))
    fig, ax = plt.subplots(figsize=(8, max(4, .29 * len(ordered) + 1.5)))
    baseline_score = runs["T00"]["macro_f1"]
    for row in ordered:
        y, score = row["experiment_id"], row["macro_f1"]
        color = (GREY, BLUE, ORANGE)[row["round"]]
        ax.hlines(y, min(baseline_score, score), max(baseline_score, score), color=color, alpha=.65)
        ax.scatter(score, y, color=color)
    ax.axvline(baseline_score, color=GREY, linestyle="--", label="T00 reference")
    ax.set(title="Transformer experiment ranking", xlabel="Validation macro F1", ylabel="Experiment")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right")
    save(fig, "04_experiment_ranking")

    sensitivity(runs, ["T00", "T01", "T02", "T03"], "learning_rate", "Initial learning rate",
                "Learning rate sensitivity", "05_learning_rate", log=True)
    sensitivity(runs, ["T00", "T04", "T05", "T06"], "dropout", "Dropout probability",
                "Dropout sensitivity", "06_dropout")
    capacity = {key: runs[key] for key in ("T00", "T09", "T10", "T05", "T15",
                                           "T12", "T16", "T14", "T17") if key in runs}
    cost_plot(capacity, "trainable_parameters", 1e6, "Trainable parameters (millions)",
              "Model capacity and validation performance", "07_model_capacity")
    cost_plot(runs, "training_seconds", 1, "Training duration (seconds)",
              "Training cost and validation performance", "08_training_cost")

    fig, ax = plt.subplots(figsize=(9, 4))
    values = np.array([[report["metrics"]["per_class"][label]["f1-score"] for label in labels]
                       for report in models.values()])
    image = ax.imshow(values, cmap="Blues", vmin=.65, vmax=1, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.1%}", ha="center", va="center", color="white" if value > .86 else "#14233a")
    ax.set(title="Per-class validation F1", xticks=range(len(labels)), xticklabels=labels,
           yticks=range(len(models)), yticklabels=list(models))
    ax.grid(False)
    fig.colorbar(image, ax=ax, format=PercentFormatter(1))
    save(fig, "09_per_class_f1")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), squeeze=False)
    for ax, (name, report) in zip(axes.flat, models.items()):
        counts = np.array(report["confusion_matrix"])
        fractions = counts / counts.sum(axis=1, keepdims=True)
        image = ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
        for (i, j), count in np.ndenumerate(counts):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=8,
                    color="white" if fractions[i, j] > .55 else "#14233a")
        ax.set(title=name, xlabel="Predicted label", ylabel="True label",
               xticks=range(len(labels)), yticks=range(len(labels)), yticklabels=labels)
        ax.set_xticklabels(labels, rotation=35, ha="right")
        ax.grid(False)
    for ax in list(axes.flat)[len(models):]:
        ax.axis("off")
    fig.suptitle("Validation confusion matrices", weight="bold", fontsize=16)
    fig.colorbar(image, ax=axes, format=PercentFormatter(1), label="Share of true class")
    save(fig, "10_confusion_matrices")

    ablation = {"Learned positions (T00)": original}
    if "T11" in runs:
        ablation["No positions (T11)"] = read_json(RUNS / "T11" / "validation.json")
    grouped_metrics(ablation, "Positional embedding ablation", "11_positional_ablation", (BLUE, GREY))
    architecture_diagrams()
    candidates = {key: original if key == "T00" else read_json(RUNS / key / "validation.json")
                  for key in ("T00", "T05", "T13", "T14") if key in runs}
    grouped_metrics(candidates, "Transformer reproducibility candidates at seed 42",
                    "13_original_vs_optimized", (GREY, BLUE, TEAL, ORANGE))
    print(f"Exported 13 PNG/PDF figure pairs to {OUTPUT}")


if __name__ == "__main__":
    main()

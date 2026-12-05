"""Generate PNG and vector PDF figures from the final metrics."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.final_models import MODEL_NAMES

METRICS = {"accuracy": "Accuracy", "macro_f1": "Macro F1", "weighted_f1": "Weighted F1"}
COLORS = ("#22577a", "#268476", "#be7542")


def plot_results(results, output):
    output.mkdir(parents=True, exist_ok=True)
    runs = results["runs"]
    labels = results["labels"]
    names = list(MODEL_NAMES.values())

    def save(figure, name):
        for extension in ("png", "pdf"):
            figure.savefig(output / f"{name}.{extension}", dpi=300, bbox_inches="tight")
        plt.close(figure)

    def bars(name, title, groups, series, horizontal=False):
        figure, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
        positions = np.arange(len(groups))
        width = 0.75 / len(series)
        for index, (label, values) in enumerate(series.items()):
            offsets = positions + (index - (len(series) - 1) / 2) * width
            if horizontal:
                axis.barh(offsets, values, height=width, label=label, color=COLORS[index])
            else:
                axis.bar(offsets, values, width=width, label=label, color=COLORS[index])
        if horizontal:
            axis.set_yticks(positions, groups)
            axis.invert_yaxis()
            axis.set_xlim(0, 1)
            axis.xaxis.set_major_formatter(PercentFormatter(1))
        else:
            axis.set_xticks(positions, groups)
            axis.set_ylim(0, 1)
            axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_title(title, loc="left")
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=len(series), frameon=False)
        save(figure, name)

    bars("overall", "Held-out test performance", names, {
        title: [runs[key]["test"][metric] for key in MODEL_NAMES]
        for metric, title in METRICS.items()
    }, horizontal=True)
    bars("validation_vs_test", "Macro F1 on validation and test", names, {
        split.title(): [runs[key][split]["macro_f1"] for key in MODEL_NAMES]
        for split in ("validation", "test")
    }, horizontal=True)
    bars("transformer_comparison", "Original and optimized Transformer on test", list(METRICS.values()), {
        MODEL_NAMES[key]: [runs[key]["test"][metric] for metric in METRICS]
        for key in ("t00", "t14")
    })
    bars("t14_seeds", "T14 test performance across seeds", list(results["t14_seeds"]), {
        title: [runs[key]["test"][metric] for key in results["t14_seeds"].values()]
        for metric, title in METRICS.items()
    })

    figure, axis = plt.subplots(figsize=(8.5, 3.6), layout="constrained")
    scores = np.array([
        [runs[key]["test"]["per_class"][label]["f1-score"] for label in labels]
        for key in MODEL_NAMES
    ])
    image = axis.pcolormesh(scores, cmap="Blues", vmin=0, vmax=1)
    axis.invert_yaxis()
    axis.set_xticks(np.arange(len(labels)) + 0.5, labels)
    axis.set_yticks(np.arange(len(names)) + 0.5, names)
    for (row, column), value in np.ndenumerate(scores):
        axis.text(column + 0.5, row + 0.5, f"{value:.1%}", ha="center", va="center",
                  color="white" if value > 0.65 else "#152536")
    figure.colorbar(image, ax=axis, format=PercentFormatter(1), label="F1")
    axis.set_title("Per-class test F1", loc="left")
    save(figure, "per_class_f1")

    figure, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    matrices = [np.array(runs[key]["test"]["confusion"]) for key in MODEL_NAMES]
    maximum = max(matrix.max() for matrix in matrices)
    for axis, name, matrix in zip(axes.flat, names, matrices):
        image = axis.pcolormesh(matrix, cmap="Blues", vmin=0, vmax=maximum)
        axis.invert_yaxis()
        axis.set_aspect("equal")
        axis.set_title(name, loc="left")
        axis.set_xticks(np.arange(len(labels)) + 0.5, labels, rotation=40, ha="right")
        axis.set_yticks(np.arange(len(labels)) + 0.5, labels)
        for (row, column), value in np.ndenumerate(matrix):
            axis.text(column + 0.5, row + 0.5, str(value), ha="center", va="center",
                      color="white" if value > maximum * 0.58 else "#152536")
    axes.flat[-1].set_axis_off()
    figure.supxlabel("Predicted emotion")
    figure.supylabel("Actual emotion")
    figure.colorbar(image, ax=list(axes.flat), label="Test examples", shrink=0.75)
    save(figure, "confusion_matrices")

"""Freeze the validation/development selection, then score the locked challenge split."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

from src.final_models import CHECKPOINTS
from src.inference import load_neural_model
from src.robustness_data import (
    CONFIG, OUTPUT, load_frozen, official_hashes, official_splits, read_json, sha256, write_json,
)
from src.robustness_metrics import batch_logits, calibration, challenge_report, fit_temperature
from scripts.train_robustness import loader, source_model

COLORS = ("#3d5875", "#277c72", "#c77634", "#785ca3", "#9e495d")


def select(reports, tolerance):
    """Select the best candidate model based on validation and development performance."""
    baseline = reports["T14"]
    floor = baseline["validation"]["raw"]["macro_f1"] - tolerance
    baseline_dev = baseline["development"]["scored"]["macro_f1"]
    eligible = [
        key for key, report in reports.items() if key != "T14"
        and report["validation"]["raw"]["macro_f1"] >= floor
    ]
    ranked = sorted(eligible, key=lambda key: (
        -reports[key]["development"]["scored"]["macro_f1"],
        reports[key]["validation"]["raw"]["nll"], key,
    ))
    winner = ranked[0] if ranked and reports[ranked[0]]["development"]["scored"]["macro_f1"] > baseline_dev else "T14"
    return winner, floor, ranked


def compare_rows(original, candidate):
    """Compare the predictions of the original and candidate models row by row."""
    changes = {"improvements": [], "regressions": [], "qualitative": []}
    for first, second in zip(original["predictions"], candidate["predictions"], strict=True):
        target = first["target_emotion"]
        if not target:
            kind = "qualitative"
        elif first["prediction"] != target == second["prediction"]:
            kind = "improvements"
        elif first["prediction"] == target != second["prediction"]:
            kind = "regressions"
        else:
            continue
        changes[kind].append({
            "text": first["text"], "target": target, "category": first["category"],
            "variant": first["variant"],
            "descriptive_emotions": first["secondary_emotions"], "notes": first["annotation_notes"],
            "original": [first["prediction"], first["confidence"]],
            "candidate": [second["prediction"], second["confidence"]],
        })
    return changes


def figures(summary, output):
    """Create figures of the robustness evaluation."""
    output.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(output / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def bars(ax, labels, groups, ylabel):
        x = np.arange(len(labels))
        width = 0.75 / len(groups)
        for i, (name, values) in enumerate(groups.items()):
            ax.bar(x + width * (i - (len(groups) - 1) / 2), values, width, color=COLORS[i], label=name)
        ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.02), ylabel=ylabel)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        if len(groups) > 1:
            ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    reports = summary["metrics"]
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    bars(ax, list(reports), {"Model": [r["validation"]["raw"]["macro_f1"] for r in reports.values()]},
         "Official validation macro F1")
    ax.axhline(summary["selection"]["validation_floor"], color="#444444", linestyle="--",
               label="Eligibility floor")
    ax.legend(frameon=False)
    save(fig, "validation_macro_f1")

    locked = summary["locked_evaluation"]
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    bars(ax, ["Accuracy", "Macro F1", "Pair changed", "Pair both correct"], {
        key: [r["scored"]["accuracy"], r["scored"]["macro_f1"],
              r["pairs"]["changed"] / r["pairs"]["count"],
              r["pairs"]["both_correct"] / r["pairs"]["count"]] for key, r in locked.items()
    }, "Locked challenge score")
    save(fig, "robustness_performance")

    fig, ax = plt.subplots(figsize=(7.5, 3.5), layout="constrained")
    categories = list(locked["T14"]["categories"])
    bars(ax, [c.replace("_", " ").title() for c in categories], {
        key: [r["categories"][c]["accuracy"] for c in categories] for key, r in locked.items()
    }, "Locked challenge accuracy")
    save(fig, "category_performance")

    fig, axes = plt.subplots(1, len(reports), figsize=(13, 3), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    for ax, (key, report) in zip(axes[0], reports.items()):
        ax.plot([0, 1], [0, 1], linestyle=":", color="#666666")
        for setting, color in zip(("raw", "calibrated"), COLORS):
            bins = [b for b in report["validation"][setting]["reliability"] if b["count"]]
            ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins],
                    marker="o", markersize=3, color=color, label=setting.title())
        ax.set(title=key, xlim=(0, 1), ylim=(0, 1))
    axes[0, 0].set_ylabel("Observed accuracy")
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.supxlabel("Mean confidence per occupied bin (official validation)")
    save(fig, "reliability")

    fig, axes = plt.subplots(1, len(reports), figsize=(13, 3), sharex=True, sharey=True,
                             layout="constrained", squeeze=False)
    edges = np.linspace(0, 1, 16)
    for ax, (key, report) in zip(axes[0], reports.items()):
        samples = report["validation"]["raw"]["confidence_samples"]
        for name, color in zip(("correct", "incorrect"), COLORS):
            if samples[name]:
                ax.hist(samples[name], bins=edges, weights=np.ones(len(samples[name])) / len(samples[name]),
                        histtype="step", linewidth=1.7, color=color, label=name.title())
        ax.set(title=key, xlim=(0, 1))
    axes[0, 0].set_ylabel("Fraction within outcome")
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.supxlabel("Raw confidence (official validation)")
    save(fig, "confidence_distribution")

    import textwrap

    cases = summary["sentence_comparisons"]
    examples = [row for kind in ("improvements", "regressions")
                for row in [r for r in cases[kind] if r["variant"] == "base"][:2]]
    examples += [next(row for row in cases["qualitative"] if row["category"] == category)
                 for category in ("mixed", "neutral")]
    selected = summary["selection"]["selected"]
    fig, ax = plt.subplots(figsize=(10, max(2.8, len(examples) * 0.73)), layout="constrained")
    ax.axis("off")
    table = ax.table(colLabels=["Locked challenge sentence", "Target", "T14", selected if selected != "T14" else "Retained T14"],
                     colWidths=[0.54, 0.12, 0.17, 0.17], cellLoc="left", loc="center",
                     cellText=[[textwrap.fill(r["text"], 64), r["target"] or r["category"],
                                f"{r['original'][0]} {r['original'][1]:.0%}",
                                f"{r['candidate'][0]} {r['candidate'][1]:.0%}"] for r in examples])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.8)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e1e9ed" if row == 0 else "#f4f6f7" if row % 2 else "white")
    save(fig, "sentence_predictions")


def evaluate(output, cpu_threads):
    settings = read_json(CONFIG)
    torch.set_num_threads(cpu_threads)
    original, encoder, _, source_hash = source_model(settings)
    _, development, locked, hashes = load_frozen()
    train, validation = official_splits()
    hashes.update(official_hashes(train, validation))
    logits, targets = batch_logits(original, loader(validation, encoder, settings["batch_size"]))
    temperature = fit_temperature(logits, targets)
    reports = {"T14": {
        "temperature": temperature,
        "validation": {"raw": calibration(logits, targets),
                       "calibrated": calibration(logits, targets, temperature)},
        "development": challenge_report(original, encoder, development, temperature),
    }}
    for arm in settings["experiments"]:
        path = output / arm
        report = read_json(path / "report.json")
        configuration = report["configuration"]
        expected = {**{k: v for k, v in settings.items() if k != "experiments"},
                    **settings["experiments"][arm], "id": arm, "smoke": False,
                    "dataset_hashes": hashes}
        if any(configuration.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Mismatched full experiment: {arm}")
        if sha256(path / "best.pt") != report["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {arm}")
        reports[arm] = report

    winner, floor, ranked = select(reports, settings["validation_tolerance"])
    selection = dict(
        selected=winner, validation_floor=floor, eligible_ranked=ranked,
        reason="Improved development macro F1 within validation tolerance"
        if winner != "T14" else "No eligible adjustment improved development macro F1",
        source_sha256=source_hash, dataset_hashes=hashes,
        report_hashes={key: sha256(output / key / "report.json") for key in settings["experiments"]},
        original_temperature=temperature,
        temperature=reports[winner]["temperature"],
        checkpoint=f"{winner}/best.pt" if winner != "T14" else None,
        checkpoint_sha256=reports[winner]["checkpoint_sha256"] if winner != "T14" else source_hash,
    )
    selection_path = output / "selection.json"
    if selection_path.exists() and read_json(selection_path) != selection:
        raise ValueError("Selection inputs changed after freezing. Use a separate output directory.")
    write_json(selection_path, selection)
    print(f"Frozen candidate {winner}. Scoring locked challenge split.", flush=True)
    locked_results = {"T14": challenge_report(original, encoder, locked, temperature)}
    if winner != "T14":
        candidate, candidate_encoder, _ = load_neural_model(output / selection["checkpoint"])
        locked_results[winner] = challenge_report(candidate, candidate_encoder, locked, selection["temperature"])
    summary = {
        "selection": selection, "metrics": reports, "locked_evaluation": locked_results,
        "sentence_comparisons": compare_rows(locked_results["T14"], locked_results[winner]),
    }
    if sha256(CHECKPOINTS["t14"]) != source_hash:
        raise RuntimeError("Source checkpoint changed during evaluation")
    figures(summary, output / "figures")
    write_json(output / "summary.json", summary)
    print(f"Saved summary and figures in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    evaluate(args.output_dir, args.cpu_threads)

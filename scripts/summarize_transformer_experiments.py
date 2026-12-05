"""Rank completed Transformer validation runs and report missing or failed runs."""

import argparse
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "transformer_experiments.json"
REFERENCE = ROOT / "results" / "transformer" / "validation.json"
RUNS = ROOT / "results" / "transformer_optimization"
METRICS = ("accuracy", "macro_f1", "weighted_f1")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_settings(report):
    config = report["configuration"]
    model = report["model_parameters"]
    return {
        **{key: config[key] for key in
           ("seed", "batch_size", "learning_rate", "weight_decay", "max_epochs", "patience")},
        **{key: model[key] for key in
           ("embedding_dim", "feedforward_dim", "num_layers", "num_heads", "max_length", "dropout")},
        "positions": model["use_positions"],
        "class_weighted": bool(config.get("class_weighting")),
        "scheduler": bool(config.get("scheduler")),
    }


def protocol(report):
    config = report["configuration"]
    return (
        report["architecture"], report["split"], report["label_order"],
        *(config[key] for key in ("dataset", "dataset_config", "dataset_revision",
                                  "train_examples", "validation_examples", "smoke",
                                  "optimizer", "selection_metric")),
    )


def scores(report, labels):
    values = {key: report["metrics"][key] for key in METRICS}
    values.update({f"f1_{label}": report["metrics"]["per_class"][label]["f1-score"] for label in labels})
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in values.values()):
        raise ValueError("Invalid validation metric")
    return values


def summarize(runs_dir=RUNS):
    experiments = read_json(CONFIG)
    reference = read_json(REFERENCE)
    labels = reference["label_order"]
    reference_scores = scores(reference, labels)
    reference_settings = run_settings(reference)
    rows = []
    for experiment_id, experiment in experiments.items():
        overrides = experiment["overrides"]
        row = {"experiment_id": experiment_id, "description": experiment["description"],
               "round": 0 if experiment_id == "T00" else 1 if int(experiment_id[1:]) <= 11 else 2,
               **reference_settings, **overrides}
        rows.append(row)
        try:
            report = reference
            if experiment_id != "T00":
                directory = runs_dir / experiment_id
                report_path = directory / "validation.json"
                if not directory.exists():
                    row.update(status="missing", detail="Run directory is absent")
                    continue
                if not report_path.is_file():
                    failure = directory / "failure.json"
                    if failure.is_file():
                        row.update(status="failed", detail=read_json(failure)["error"])
                    else:
                        row.update(status="incomplete", detail="No final validation report")
                    continue
                report = read_json(report_path)
                if report["experiment_id"] != experiment_id or protocol(report) != protocol(reference):
                    raise ValueError("Experiment ID or validation protocol differs from the expected run")
                if run_settings(report) != (reference_settings | overrides):
                    raise ValueError("Saved hyperparameters differ from the configured experiment")
                for plot in ("learning_curves.png", "validation_confusion.png"):
                    if not (directory / plot).is_file():
                        raise ValueError(f"Missing {plot}")
            values = scores(report, labels)
            seconds = report["training_seconds"]
            parameters = report["trainable_parameters"]
            epoch = report["best_epoch"]
            if not math.isfinite(seconds) or seconds <= 0 or parameters <= 0 or epoch <= 0:
                raise ValueError("Invalid training metadata")
            row.update(status="completed", **values, training_seconds=seconds,
                       trainable_parameters=parameters, best_epoch=epoch)
            row.update({f"delta_{key}": value - reference_scores[key] for key, value in values.items()})
        except (OSError, KeyError, TypeError, ValueError) as error:
            if experiment_id == "T00":
                raise
            row.update(status="failed", detail=str(error))

    ranked = sorted((row for row in rows if row["status"] == "completed"),
                    key=lambda row: (-row["macro_f1"], row["experiment_id"]))
    for rank, row in enumerate(ranked, start=1):
        row["rank"] = rank
    return ranked + [row for row in rows if row["status"] != "completed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RUNS)
    parser.add_argument("--output-dir", type=Path, help="Write summaries separately from the run directory")
    args = parser.parse_args()
    rows = summarize(args.results_dir)
    output_dir = args.output_dir or args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    for extension in ("csv", "json"):
        output = output_dir / f"summary.{extension}"
        temporary = output.with_suffix(f".{extension}.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            if extension == "json":
                json.dump(rows, handle, indent=2, allow_nan=False)
                handle.write("\n")
            else:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        temporary.replace(output)
    for row in rows:
        if row["status"] == "completed":
            print(f"{row['rank']:2}. {row['experiment_id']}  macro F1 {row['macro_f1']:.2%}")
        else:
            print(f"    {row['experiment_id']}  {row['status']}: {row['detail']}")


if __name__ == "__main__":
    main()

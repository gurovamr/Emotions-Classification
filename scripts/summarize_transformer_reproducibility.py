"""Aggregate validation reports for the three-seed Transformer comparison."""

import argparse
import json
import math
import statistics
from pathlib import Path

if __package__:
    from .summarize_transformer_experiments import REFERENCE, ROOT, RUNS, protocol, read_json, scores
else:
    from summarize_transformer_experiments import REFERENCE, ROOT, RUNS, protocol, read_json, scores

RESULTS = ROOT / "results" / "reproducibility"
EXPERIMENTS = ("T00", "T05", "T13", "T14")
SEEDS = (42, 43, 44)


def summarize(results_dir=RESULTS):
    reference = read_json(REFERENCE)
    labels = reference["label_order"]
    runs, summaries = [], []
    for experiment in EXPERIMENTS:
        original_path = REFERENCE if experiment == "T00" else RUNS / experiment / "validation.json"
        original = read_json(original_path)
        if (protocol(original) != protocol(reference) or original["configuration"]["seed"] != 42
                or (experiment != "T00" and original["experiment_id"] != experiment)):
            raise ValueError(f"Unexpected seed-42 reference: {original_path}")

        completed = []
        for seed in SEEDS:
            path = original_path if seed == 42 else results_dir / experiment / f"seed_{seed}" / "validation.json"
            row = {"experiment_id": experiment, "seed": seed}
            runs.append(row)
            try:
                if not path.is_file():
                    failure = path.with_name("failure.json")
                    if failure.is_file():
                        row.update(status="failed", detail=read_json(failure)["error"])
                    else:
                        row.update(status="incomplete" if path.parent.exists() else "missing")
                    continue
                report = original if seed == 42 else read_json(path)
                if (seed != 42 and report["experiment_id"] != experiment
                        or protocol(report) != protocol(original)
                        or report["configuration"] != (original["configuration"] | {"seed": seed})
                        or report["model_parameters"] != original["model_parameters"]
                        or report["tokenizer"] != original["tokenizer"]):
                    raise ValueError("Run settings or validation protocol differ from the reference")
                seconds = report["training_seconds"]
                if not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError("Invalid training duration")
                row.update(status="completed", **scores(report, labels), training_seconds=seconds)
                completed.append(row)
            except (OSError, KeyError, TypeError, ValueError) as error:
                row.update(status="invalid", detail=str(error))

        metrics = {}
        if completed:
            for name in (*scores(original, labels), "training_seconds"):
                values = [row[name] for row in completed]
                metrics[name] = {"mean": statistics.mean(values),
                                 "sample_sd": statistics.stdev(values) if len(values) > 1 else None}
        summaries.append({"experiment_id": experiment, "n": len(completed), "metrics": metrics})

    winner = None
    if all(row["n"] == len(SEEDS) for row in summaries):
        winner = min(summaries, key=lambda row: (-row["metrics"]["macro_f1"]["mean"],
                                                row["metrics"]["macro_f1"]["sample_sd"],
                                                row["metrics"]["training_seconds"]["mean"],
                                                row["experiment_id"]))["experiment_id"]
    return {"label_order": labels, "seeds": SEEDS, "runs": runs, "configurations": summaries,
            "selected_experiment": winner}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, help="Write JSON to a separate file")
    args = parser.parse_args()
    report = summarize(args.results_dir)
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(args.output)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()

"""Train the Transformer from the repository root with Python."""

import argparse
import json
import math
import os
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from src.emotion_data import DATASET_CONFIG, DATASET_ID, DATASET_REVISION, SEED, load_emotion_splits
from src.inference import load_classifier
from src.models import TransformerClassifier
from src.text_input import MAX_LENGTH, TextEncoder, collate_texts
from src.training import evaluate, fit, seed_everything
from scripts.train_bigru import save_plots

EXPERIMENTS = Path(__file__).resolve().parent / "configs" / "transformer_experiments.json"
REPRODUCIBILITY_EXPERIMENTS = ("T00", "T05", "T13", "T14")
REPRODUCIBILITY_SEEDS = (43, 44)


def class_weights_from_counts(counts):
    """Return N / (K * n_c) in the dataset's canonical label order."""
    if any(count == 0 for count in counts):
        raise ValueError("Class-weighted training requires every class in the training split")
    return [sum(counts) / (len(counts) * count) for count in counts]


def compare_validation(metrics, labels):
    results = Path(__file__).resolve().parent / "results"
    baseline = json.loads((results / "baseline_validation.json").read_text(encoding="utf-8"))
    bigru = json.loads((results / "bigru" / "validation.json").read_text(encoding="utf-8"))
    for report in (baseline, bigru):
        config = report["configuration"]
        if (report["split"], config["dataset"], config["dataset_config"],
            config["dataset_revision"], report.get("label_order", config.get("label_order"))) != (
            "validation", DATASET_ID, DATASET_CONFIG, DATASET_REVISION, labels
        ):
            raise ValueError("Reference report uses a different validation protocol")
    baseline_metrics = next(row["metrics"] for row in baseline["models"]
                            if row["model"] == "TF-IDF + logistic regression")
    return {
        name: {
            "baseline": baseline_metrics[name],
            "bigru": bigru["metrics"][name],
            "transformer": metrics[name],
            "delta_vs_baseline": metrics[name] - baseline_metrics[name],
            "delta_vs_bigru": metrics[name] - bigru["metrics"][name],
        }
        for name in ("accuracy", "macro_f1", "weighted_f1")
    }


def check_gradient(gradient):
    if not torch.isfinite(gradient).all():
        raise RuntimeError("Smoke training produced a nonfinite gradient")


def run(args):
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the GPU allocation and PyTorch build.")
    if args.smoke:
        torch.set_num_threads(1)
    elif os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))

    splits = load_emotion_splits()
    train, validation = splits["train"], splits["validation"]
    labels = train.features["label"].names
    if args.smoke:
        train = train.shuffle(seed=args.seed).select(range(128))
        validation = validation.shuffle(seed=args.seed).select(range(64))

    encoder = TextEncoder.fit(train["text"])
    encoder.max_length = args.max_length
    config = {
        "seed": args.seed, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
        "max_epochs": 1 if args.smoke else args.max_epochs, "patience": args.patience,
        "optimizer": "AdamW", "weight_decay": args.weight_decay, "loss": "CrossEntropyLoss",
        "selection_metric": "macro_f1", "dataset": DATASET_ID,
        "dataset_config": DATASET_CONFIG, "dataset_revision": DATASET_REVISION,
        "train_examples": len(train), "validation_examples": len(validation),
        "smoke": args.smoke,
    }
    class_weights = None
    if args.class_weighted:
        counts = torch.bincount(torch.tensor(train["label"]), minlength=len(labels)).tolist()
        weights = class_weights_from_counts(counts)
        class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
        config["loss"] = "Class-weighted CrossEntropyLoss"
        config["class_weighting"] = {
            "formula": "N / (K * n_c)",
            "training_counts": dict(zip(labels, counts)),
            "weights": dict(zip(labels, weights)),
        }
    if args.scheduler:
        config["scheduler"] = {
            "name": "ReduceLROnPlateau", "monitor": "macro_f1", "mode": "max",
            "factor": 0.5, "patience": args.scheduler_patience, "threshold": 0.0,
            "threshold_mode": "abs", "cooldown": 0, "min_lr": 0.0, "eps": 1e-8,
        }
    train_loader = DataLoader(
        encoder.encode_split(train), batch_size=config["batch_size"],
        collate_fn=collate_texts, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = DataLoader(
        encoder.encode_split(validation), batch_size=config["batch_size"], collate_fn=collate_texts,
    )
    parameters = dict(
        vocab_size=len(encoder.vocabulary), num_classes=len(labels),
        embedding_dim=args.embedding_dim, num_layers=args.num_layers, num_heads=args.num_heads,
        feedforward_dim=args.feedforward_dim, max_length=args.max_length, dropout=args.dropout,
        use_positions=args.positions,
    )
    model = TransformerClassifier(**parameters).to(device)
    if args.smoke:
        for parameter in model.parameters():
            parameter.register_hook(check_gradient)
    output = args.output_dir
    checkpoint_path = output / "best.pt"
    checkpoint_metadata = {
        "architecture": "transformer", "model_parameters": parameters,
        "text_encoder": asdict(encoder), "label_order": labels, "training_config": config,
    }

    def save_best(classifier, epoch):
        weights = {name: tensor.detach().cpu() for name, tensor in classifier.state_dict().items()}
        temporary = output / "best.tmp"
        torch.save({**checkpoint_metadata, "weights": weights, "epoch": epoch}, temporary)
        temporary.replace(checkpoint_path)

    history, best_epoch, seconds = fit(
        model, train_loader, validation_loader, device, labels, config, save_best,
        class_weights=class_weights,
    )
    if args.smoke and not all(math.isfinite(history[0][key]) for key in ("train_loss", "validation_loss")):
        raise RuntimeError("Smoke training produced a nonfinite loss")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["weights"])
    _, metrics, targets, predictions = evaluate(
        model, validation_loader, nn.CrossEntropyLoss(), device, labels
    )
    matrix = confusion_matrix(targets, predictions, labels=range(len(labels)))

    example = load_classifier(checkpoint_path)("I can't believe how well that went today.")
    probabilities = example["probabilities"]
    if set(probabilities) != set(labels) or not math.isclose(
        sum(probabilities.values()), 1.0, abs_tol=1e-6
    ):
        raise RuntimeError("Reloaded model returned invalid class probabilities")

    report = {
        "architecture": "transformer", "split": "validation", "configuration": config, "label_order": labels,
        "model_parameters": parameters, "tokenizer": encoder.tokenizer,
        "max_length": encoder.max_length, "best_epoch": best_epoch, "history": history,
        "metrics": metrics, "confusion_matrix": matrix.tolist(), "training_seconds": seconds,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "hardware": {"device": str(device), "platform": platform.platform(),
                     "cpu": platform.processor() or platform.machine(),
                     "torch_threads": torch.get_num_threads(),
                     "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                     "cuda_build": torch.version.cuda},
        "versions": {"python": platform.python_version(),
                     **{name: version(name) for name in
                        ("torch", "datasets", "numpy", "scikit-learn", "matplotlib")}},
        "cpu_inference_verified": True,
    }
    if args.experiment:
        report["experiment_id"] = args.experiment
    if not args.smoke:
        report["validation_comparison"] = compare_validation(metrics, labels)
    save_plots(output, history, matrix, labels)
    temporary_report = output / "validation.tmp"
    temporary_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary_report.replace(output / "validation.json")
    print(f"Saved validation report, plots and best checkpoint to {output}")


def parse_args(argv=None):
    experiments = json.loads(EXPERIMENTS.read_text(encoding="utf-8"))
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument(
        "--experiment", choices=experiments,
        help="Use a named experiment. T00 is available for reproducibility runs.",
    )
    parser = argparse.ArgumentParser(description=__doc__, parents=[selector])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Run one epoch on small CPU subsets")
    parser.add_argument("--output-dir", type=Path, help="New directory for run artifacts")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--reproducibility", action="store_true",
                        help="Repeat T00, T05, T13 or T14 with seed 43 or 44")
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--feedforward-dim", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--positions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--class-weighted", action="store_true")
    parser.add_argument("--scheduler", action="store_true", help="Reduce LR when macro F1 plateaus")
    parser.add_argument("--scheduler-patience", type=int, default=1)
    parser.add_argument("--print-config", action="store_true", help="Print resolved arguments without training")
    selected, _ = selector.parse_known_args(argv)
    overrides = experiments[selected.experiment]["overrides"] if selected.experiment else {}
    tuning_arguments = {
        "seed", "embedding_dim", "num_layers", "num_heads", "feedforward_dim", "max_length",
        "dropout", "positions", "batch_size", "learning_rate", "weight_decay", "max_epochs",
        "patience", "class_weighted", "scheduler", "scheduler_patience",
    }
    if overrides.keys() - tuning_arguments:
        parser.error(f"{selected.experiment} contains unknown hyperparameters")
    parser.set_defaults(**overrides)
    args = parser.parse_args(argv)
    if args.reproducibility:
        if args.experiment not in REPRODUCIBILITY_EXPERIMENTS or args.seed not in REPRODUCIBILITY_SEEDS:
            parser.error("--reproducibility requires T00, T05, T13 or T14 and --seed 43 or 44")
        if args.device != "cpu":
            parser.error("--reproducibility requires CPU")
        tuning_arguments.remove("seed")
    elif args.experiment == "T00":
        parser.error("T00 reuses the completed reference unless --reproducibility is set")
    if args.experiment and any(
        getattr(args, name) != parser.get_default(name) for name in tuning_arguments
    ):
        parser.error("Named experiment hyperparameters are fixed. Omit --experiment for custom runs.")
    for name in ("embedding_dim", "num_layers", "num_heads", "feedforward_dim", "max_length",
                 "batch_size", "max_epochs", "patience", "learning_rate"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0 <= args.dropout <= 1 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("Use dropout in [0, 1] and a finite nonnegative weight decay")
    if args.embedding_dim % args.num_heads:
        parser.error("--embedding-dim must be divisible by --num-heads")
    if args.scheduler and not 0 <= args.scheduler_patience < args.patience - 1:
        parser.error("--scheduler-patience must be nonnegative and at least two below --patience")
    if args.smoke and args.device != "cpu":
        parser.error("--smoke requires CPU")
    if args.output_dir is None and args.reproducibility:
        directory = "transformer_smoke/reproducibility" if args.smoke else "reproducibility"
        args.output_dir = Path("results") / directory / args.experiment / f"seed_{args.seed}"
    if args.output_dir is None:
        args.output_dir = Path("results/transformer_smoke" if args.smoke else "results/transformer")
        if args.experiment:
            if not args.smoke:
                args.output_dir = Path("results/transformer_optimization")
            args.output_dir /= args.experiment
    if args.smoke or args.experiment:
        reference = Path("results/transformer").resolve()
        if args.output_dir.resolve().is_relative_to(reference):
            parser.error("Use an output directory outside results/transformer")
    return args


def main():
    args = parse_args()
    if args.print_config:
        print(json.dumps(vars(args), indent=2, default=str))
        return
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        run(args)
    except Exception as error:
        (args.output_dir / "failure.json").write_text(
            json.dumps({"error": str(error)}, indent=2) + "\n", encoding="utf-8",
        )
        raise


if __name__ == "__main__":
    main()

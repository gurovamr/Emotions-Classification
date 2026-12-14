"""Train the BiGRU from the repository root with Python."""

import argparse
import json
import math
import os
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from src.emotion_data import DATASET_CONFIG, DATASET_ID, DATASET_REVISION, SEED, load_emotion_splits
from src.inference import load_classifier
from src.models import BiGRUClassifier
from src.text_input import TextEncoder, collate_texts
from src.training import evaluate, fit, seed_everything


def save_plots(output, history, matrix, labels):
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key, name in (("train_loss", "Train"), ("validation_loss", "Validation")):
        axes[0].plot(epochs, [row[key] for row in history], marker="o", label=name)
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy loss", xticks=epochs)
    axes[0].legend()
    axes[1].plot(epochs, [row["validation_macro_f1"] for row in history], marker="o")
    axes[1].set(xlabel="Epoch", ylabel="Validation macro F1", xticks=epochs)
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)

    display = ConfusionMatrixDisplay(matrix, display_labels=labels)
    display.plot(cmap="Blues", colorbar=False)
    display.figure_.tight_layout()
    display.figure_.savefig(output / "validation_confusion.png", dpi=150)
    plt.close(display.figure_)


def load_baseline_metrics(baseline_path, labels):
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    configuration = baseline["configuration"]
    if (baseline["split"], configuration["dataset"], configuration["dataset_config"],
        configuration["dataset_revision"], configuration["label_order"]) != (
        "validation", DATASET_ID, DATASET_CONFIG, DATASET_REVISION, labels
    ):
        raise ValueError("Baseline and BiGRU validation protocols differ")
    return next(row["metrics"] for row in baseline["models"]
                if row["model"] == "TF-IDF + logistic regression")


def baseline_comparison(metrics, reference):
    comparison = {}

    def add(name, before, after):
        comparison[name] = {"baseline": before, "bigru": after, "delta": after - before}

    for key in ("accuracy", "macro_f1", "weighted_f1"):
        add(key, reference[key], metrics[key])
    for label in ("love", "surprise"):
        for key in ("precision", "recall", "f1-score"):
            add(f"{label} {key}", reference["per_class"][label][key],
                metrics["per_class"][label][key])
    return comparison


def run(args):
    seed_everything(SEED)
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
    reference = None
    if args.smoke:
        train = train.shuffle(seed=SEED).select(range(128))
        validation = validation.shuffle(seed=SEED).select(range(64))
    else:
        reference = load_baseline_metrics(
            Path(__file__).parent / "results" / "baseline_validation.json", labels
        )

    encoder = TextEncoder.fit(train["text"])
    config = {
        "seed": SEED, "batch_size": 64, "learning_rate": 0.001,
        "max_epochs": 1 if args.smoke else 20, "patience": 4,
        "optimizer": "AdamW", "weight_decay": 0.01, "loss": "CrossEntropyLoss",
        "selection_metric": "macro_f1", "dataset": DATASET_ID,
        "dataset_config": DATASET_CONFIG, "dataset_revision": DATASET_REVISION,
        "train_examples": len(train), "validation_examples": len(validation),
        "smoke": args.smoke,
    }
    train_loader = DataLoader(
        encoder.encode_split(train), batch_size=config["batch_size"],
        collate_fn=collate_texts, shuffle=True, generator=torch.Generator().manual_seed(SEED),
    )
    validation_loader = DataLoader(
        encoder.encode_split(validation), batch_size=config["batch_size"], collate_fn=collate_texts,
    )
    parameters = dict(vocab_size=len(encoder.vocabulary), num_classes=len(labels),
                      embedding_dim=128, hidden_dim=64, dropout=0.3)
    model = BiGRUClassifier(**parameters).to(device)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    checkpoint_path = output / "best.pt"
    checkpoint_metadata = {
        "architecture": "bigru", "model_parameters": parameters,
        "text_encoder": asdict(encoder), "label_order": labels, "training_config": config,
    }

    def save_best(classifier, epoch):
        weights = {name: tensor.detach().cpu() for name, tensor in classifier.state_dict().items()}
        temporary = output / "best.tmp"
        torch.save({**checkpoint_metadata, "weights": weights, "epoch": epoch}, temporary)
        temporary.replace(checkpoint_path)

    history, best_epoch, seconds = fit(
        model, train_loader, validation_loader, device, labels, config, save_best
    )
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
        "split": "validation", "configuration": config, "label_order": labels,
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
    if reference is not None:
        report["baseline_comparison"] = baseline_comparison(metrics, reference)
        print("Validation comparison (baseline -> BiGRU, delta)")
        for key, values in report["baseline_comparison"].items():
            print(f"{key}: {values['baseline']:.4f} -> {values['bigru']:.4f} ({values['delta']:+.4f})")
    save_plots(output, history, matrix, labels)
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved validation report, plots and best checkpoint to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Run one epoch on small CPU subsets")
    parser.add_argument("--output-dir", type=Path, help="New directory for run artifacts")
    args = parser.parse_args()
    if args.smoke and args.device != "cpu":
        parser.error("--smoke requires CPU")
    if args.output_dir is None:
        args.output_dir = Path("results/bigru_smoke" if args.smoke else "results/bigru")
    run(args)


if __name__ == "__main__":
    main()

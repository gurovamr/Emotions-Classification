"""Run a controlled CPU continuation from the frozen T14 seed-42 checkpoint."""

import argparse
import math
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.final_models import CHECKPOINTS
from src.inference import load_classifier, load_neural_model
from src.robustness_data import (
    CONFIG, LABELS, OUTPUT, audit, diagnose, load_frozen, official_hashes, official_splits,
    read_json, sha256, write_json,
)
from src.robustness_metrics import batch_logits, calibration, challenge_report, fit_temperature
from src.text_input import collate_texts
from src.training import fit, seed_everything


def source_model(settings):
    path = CHECKPOINTS["t14"]
    digest = sha256(path)
    if digest != settings["source_sha256"]:
        raise ValueError(f"Unexpected T14 checkpoint hash: {digest}")
    metadata = torch.load(path, map_location="cpu", weights_only=True)
    model, encoder, labels = load_neural_model(path)
    if tuple(labels) != LABELS or metadata["training_config"]["seed"] != 42:
        raise ValueError("Expected the frozen T14 seed-42 checkpoint")
    if any(not torch.equal(value, metadata["weights"][key])
           for key, value in model.state_dict().items()):
        raise RuntimeError("Initial model weights differ from checkpoint")
    return model, encoder, metadata, digest


def check_gradient(gradient):
    if not torch.isfinite(gradient).all():
        raise RuntimeError("Nonfinite gradient")


def training_plot(history, output):
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for key, label in (("train_loss", "Train"), ("validation_loss", "Validation")):
        axes[0].plot(epochs, [r[key] for r in history], marker="o", label=label)
    for key, label in (("validation_macro_f1", "Official validation"),
                       ("development_macro_f1", "Robustness development")):
        axes[1].plot(epochs, [r[key] for r in history], marker="o", label=label)
    for axis, label in zip(axes, ("Cross-entropy", "Macro F1")):
        axis.set(xlabel="Epoch", ylabel=label, xticks=epochs)
        axis.legend()
    fig.savefig(output / "learning_curves.png", dpi=250)
    plt.close(fig)


def loader(rows, encoder, batch_size, seed=None):
    return DataLoader(encoder.encode_split(rows), batch_size=batch_size,
                      collate_fn=collate_texts, shuffle=seed is not None,
                      generator=None if seed is None else torch.Generator().manual_seed(seed))


def validate_completed(output, config):
    report = read_json(output / "report.json")
    if report["configuration"] != config:
        raise ValueError(f"Existing experiment configuration differs: {output}")
    if sha256(output / "best.pt") != report["checkpoint_sha256"]:
        raise ValueError(f"Existing experiment checkpoint changed: {output}")


def experiment(args, settings, model, encoder, checkpoint, source_hash, train, validation,
               augmentation, development, hashes):
    arm = settings["experiments"][args.configuration]
    config = {key: value for key, value in settings.items() if key != "experiments"}
    config.update(arm, id=args.configuration, cpu_threads=args.cpu_threads, seed=args.seed,
                  device=args.device, smoke=args.smoke, check_finite=True, dataset_hashes=hashes,
                  model_parameters=checkpoint["model_parameters"],
                  dataset_revision=checkpoint["training_config"]["dataset_revision"],
                  selection_metric="official_validation_macro_f1")
    original = list(train)
    if args.smoke:
        original = random.Random(args.seed).sample(original, 128)
        augmentation = augmentation[:64]
        validation = validation.shuffle(seed=args.seed).select(range(192))
        config["max_epochs"] = 1
        for parameter in model.parameters():
            parameter.register_hook(check_gradient)
    # Match AdamW step counts by adding original replay examples to the unaugmented controls.
    # Both arms see every original row once before any early stopping decision.
    extra = ([{"text": row["text"], "label": LABELS.index(row["target_emotion"])}
              for row in augmentation] if arm["augmented"]
             else random.Random(args.seed).sample(original, len(augmentation)))
    train_loader = loader(original + extra, encoder, config["batch_size"], args.seed)
    val_loader = loader(validation, encoder, config["batch_size"])
    config.update(original_rows=len(original), added_rows=len(extra),
                  validation_rows=len(validation), updates_per_epoch=len(train_loader))
    output = args.output_dir / args.configuration
    if (output / "report.json").exists():
        validate_completed(output, config)
        print(f"Verified and skipped completed run {output}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)

    def save_best(classifier, epoch):
        weights = {name: value.detach().cpu() for name, value in classifier.state_dict().items()}
        temporary = output / "best.tmp"
        torch.save({**checkpoint, "training_config": config, "weights": weights, "epoch": epoch},
                   temporary)
        temporary.replace(output / "best.pt")

    def monitor(classifier):
        score = challenge_report(classifier, encoder, development, by_group=False)["scored"]
        return {"development_macro_f1": score["macro_f1"], "development_accuracy": score["accuracy"]}

    history, best, seconds = fit(model, train_loader, val_loader, args.device, LABELS, config,
                                save_best, monitor=monitor)
    for epoch in history:
        epoch["optimizer_updates"] = epoch["epoch"] * len(train_loader)
        if not all(math.isfinite(value) for value in epoch.values()):
            raise RuntimeError("Nonfinite training history")
    candidate = output / "best.pt"
    model, _, labels = load_neural_model(candidate)
    if tuple(labels) != LABELS or all(torch.equal(value, checkpoint["weights"][name])
                                     for name, value in model.state_dict().items()):
        raise RuntimeError("Checkpoint verification failed: labels or weight update")
    logits, targets = batch_logits(model, val_loader)
    temperature = fit_temperature(logits, targets)
    raw = calibration(logits, targets)
    scaled = calibration(logits, targets, temperature)
    if scaled["nll"] > raw["nll"] + 1e-12 or raw["macro_f1"] != scaled["macro_f1"]:
        raise RuntimeError("Temperature scaling verification failed")
    prediction = load_classifier(candidate)(development[0]["text"])
    if not math.isclose(sum(prediction["probabilities"].values()), 1, abs_tol=1e-6):
        raise RuntimeError("Inference did not return normalized probabilities")
    if sha256(CHECKPOINTS["t14"]) != source_hash:
        raise RuntimeError("Source checkpoint changed during training")
    training_plot(history, output)
    write_json(output / "report.json", dict(
        configuration=config, best_epoch=best, history=history, duration_seconds=seconds,
        optimizer_updates=len(history) * len(train_loader), initial_weights_verified=True,
        saved_weights_changed=True, finite_gradients_verified=args.smoke,
        checkpoint_sha256=sha256(candidate), temperature=temperature,
        validation={"raw": raw, "calibrated": scaled},
        development=challenge_report(model, encoder, development, temperature),
    ))
    print(f"Finished {args.configuration} in {seconds:.1f}s, "
          f"{len(history) * len(train_loader)} updates", flush=True)


def main():
    settings = read_json(CONFIG)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configuration", choices=settings["experiments"])
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--seed", type=int, default=settings["seed"])
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.cpu_threads < 1 or not (args.preflight or args.configuration):
        parser.error("use a positive thread count and provide --preflight or --configuration")
    args.output_dir = (args.output_dir or (OUTPUT / "smoke" if args.smoke else OUTPUT)).resolve()
    if args.smoke and args.output_dir == OUTPUT:
        parser.error("smoke artifacts require a separate output directory")
    torch.set_num_threads(args.cpu_threads)
    seed_everything(args.seed)
    model, encoder, checkpoint, digest = source_model(settings)
    augmentation, development, evaluation, hashes = load_frozen()
    train, validation = official_splits()
    hashes.update(official_hashes(train, validation))
    audit_result = audit(train, validation, augmentation, development, evaluation, encoder)
    if args.preflight:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "preflight.json", {
            "audit": audit_result, "diagnostics": diagnose(train, encoder, development),
            "source_sha256": digest, "dataset_hashes": hashes,
            "architecture": checkpoint["model_parameters"], "torch_version": str(torch.__version__),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        })
        print(f"Verified CPU PyTorch {torch.__version__}, frozen T14 and datasets", flush=True)
    if args.configuration:
        experiment(args, settings, model, encoder, checkpoint, digest, train, validation,
                   augmentation, development, hashes)


if __name__ == "__main__":
    main()

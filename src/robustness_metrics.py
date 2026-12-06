"""Confidence, calibration and challenge metrics for the robustness extension."""

from collections import defaultdict
import math

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from torch.nn import functional as F

from src.evaluation import classification_metrics
from src.robustness_data import LABELS, token_details
from src.text_input import collate_texts


@torch.inference_mode()
def batch_logits(model, loader):
    model.eval()
    logits, targets = [], []
    for tokens, lengths, labels in loader:
        logits.append(model(tokens, lengths))
        targets.append(labels)
    scores = torch.cat(logits)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite logits")
    return scores, torch.cat(targets)


def calibration(logits, targets, temperature=1.0):
    scaled = logits.double() / temperature
    p = scaled.softmax(dim=1)
    if not torch.allclose(p.sum(dim=1), torch.ones(len(p), dtype=p.dtype)):
        raise ValueError("Invalid probabilities")
    confidence, predictions = p.max(dim=1)
    correct = predictions.eq(targets)
    assignments = (confidence * 10).long().clamp(max=9)
    bins = []
    for index in range(10):
        mask = assignments.eq(index)
        count = int(mask.sum())
        bins.append(dict(
            lower=index / 10, upper=(index + 1) / 10, count=count,
            confidence=float(confidence[mask].mean()) if count else None,
            accuracy=float(correct[mask].double().mean()) if count else None,
        ))
    return {
        **classification_metrics(targets.tolist(), predictions.tolist(), LABELS),
        "nll": float(F.cross_entropy(scaled, targets)),
        "brier": float((p - F.one_hot(targets, len(LABELS))).square().sum(dim=1).mean()),
        "ece": sum(b["count"] * abs(b["confidence"] - b["accuracy"]) for b in bins
                   if b["count"]) / len(targets),
        "confidence_correct": float(confidence[correct].mean()) if correct.any() else None,
        "confidence_incorrect": float(confidence[~correct].mean()) if (~correct).any() else None,
        "reliability": bins,
        "confidence_samples": {"correct": confidence[correct].tolist(),
                               "incorrect": confidence[~correct].tolist()},
    }


def fit_temperature(logits, targets):
    logits = logits.double()

    def objective(log_temperature):
        return float(F.cross_entropy(logits / math.exp(log_temperature), targets))

    optimum = minimize_scalar(objective, bounds=(-4, 4), method="bounded")
    if not optimum.success:
        raise RuntimeError("Temperature optimization failed")
    temperature = math.exp(optimum.x) if optimum.fun < objective(0.0) else 1.0
    if not torch.equal(logits.argmax(1), (logits / temperature).argmax(1)):
        raise RuntimeError("Temperature unexpectedly changed class predictions")
    return temperature


def challenge_report(model, encoder, examples, temperature=1.0, *, by_group=True):
    encoded = [(encoder.encode(row["text"]), 0) for row in examples]
    logits, _ = batch_logits(model, [
        collate_texts(encoded[start:start + 64]) for start in range(0, len(encoded), 64)
    ])
    raw = logits.double().softmax(dim=1)
    scaled = (logits.double() / temperature).softmax(dim=1)
    rows = [
        {**row, "prediction": LABELS[int(p.argmax())], "confidence": float(p.max()),
         "probabilities": dict(zip(LABELS, p.tolist())),
         "calibrated_probabilities": dict(zip(LABELS, calibrated.tolist())),
         "unknown_count": token_details(encoder, row["text"])["unknown_count"]}
        for row, p, calibrated in zip(examples, raw, scaled)
    ]

    def score(subset):
        targets = [LABELS.index(r["target_emotion"]) for r in subset]
        predictions = [LABELS.index(r["prediction"]) for r in subset]
        correct = [r["confidence"] for r in subset if r["target_emotion"] == r["prediction"]]
        incorrect = [r["confidence"] for r in subset if r["target_emotion"] != r["prediction"]]
        return {
            "count": len(subset), **classification_metrics(targets, predictions, LABELS),
            "confidence_correct": float(np.mean(correct)) if correct else None,
            "confidence_incorrect": float(np.mean(incorrect)) if incorrect else None,
        }

    scored = [r for r in rows if r["target_emotion"]]
    result = {"scored": score(scored)}
    if not by_group:
        return result
    categories = defaultdict(list)
    pairs = defaultdict(list)
    for row in scored:
        categories[row["category"]].append(row)
        if row["variant"] == "base":
            pairs[row["group_id"]].append(row)
    outcomes = []
    for group, pair in pairs.items():
        if len(pair) != 2 or pair[0]["target_emotion"] == pair[1]["target_emotion"]:
            raise ValueError(f"Invalid contrast pair: {group}")
        outcomes.append(dict(
            group_id=group, category=pair[0]["category"],
            changed=pair[0]["prediction"] != pair[1]["prediction"],
            both_correct=all(r["prediction"] == r["target_emotion"] for r in pair),
        ))
    return {**result, "base_only": score([r for r in scored if r["variant"] == "base"]),
            "categories": {name: score(subset) for name, subset in categories.items()},
            "pairs": {"count": len(outcomes), "changed": sum(r["changed"] for r in outcomes),
                      "both_correct": sum(r["both_correct"] for r in outcomes), "groups": outcomes},
            "predictions": rows}

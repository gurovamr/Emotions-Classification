"""Architecture-independent training and validation for sequence classifiers."""

import random
from time import perf_counter

import numpy as np
import torch
from torch import nn

from src.evaluation import classification_metrics


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_epoch(model, loader, loss_function, optimizer, device, *, check_finite=False):
    model.train()
    loss_sum = 0.0
    total_weight = 0.0
    for tokens, lengths, labels in loader:
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(tokens.to(device), lengths)
        loss = loss_function(logits, labels)
        if check_finite and not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        batch_weight = len(labels)
        if loss_function.weight is not None:
            batch_weight = loss_function.weight[labels].sum().item()
        loss_sum += loss.item() * batch_weight
        total_weight += batch_weight
    return loss_sum / total_weight


@torch.inference_mode()
def evaluate(model, loader, loss_function, device, label_names):
    model.eval()
    loss_sum = 0.0
    targets, predictions = [], []
    for tokens, lengths, labels in loader:
        logits = model(tokens.to(device), lengths)
        loss_sum += loss_function(logits, labels.to(device)).item() * len(labels)
        targets.extend(labels.tolist())
        predictions.extend(logits.argmax(dim=1).tolist())
    metrics = classification_metrics(targets, predictions, label_names)
    return loss_sum / len(targets), metrics, targets, predictions


def fit(model, train_loader, validation_loader, device, label_names, config, save_best,
        *, class_weights=None, monitor=None):
    train_loss_function = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=config.get("label_smoothing", 0.0)
    )
    validation_loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = None
    if config.get("scheduler"):
        settings = config["scheduler"]
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode=settings["mode"], factor=settings["factor"],
            patience=settings["patience"], threshold=settings["threshold"],
            threshold_mode=settings["threshold_mode"], cooldown=settings["cooldown"],
            min_lr=settings["min_lr"], eps=settings["eps"],
        )
    history = []
    best_score = -1.0
    best_epoch = 0
    started = perf_counter()
    for epoch in range(1, config["max_epochs"] + 1):
        train_loss = train_epoch(model, train_loader, train_loss_function, optimizer, device,
                                 check_finite=config.get("check_finite", False))
        validation_loss, metrics, _, _ = evaluate(
            model, validation_loader, validation_loss_function, device, label_names
        )
        score = metrics["macro_f1"]
        history.append(dict(epoch=epoch, train_loss=train_loss,
                            validation_loss=validation_loss, validation_macro_f1=score))
        if monitor is not None:
            history[-1].update(monitor(model))
        if scheduler is not None:
            history[-1]["learning_rate"] = optimizer.param_groups[0]["lr"]
        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} | "
              f"validation loss {validation_loss:.4f} | macro F1 {score:.4f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch
            save_best(model, epoch)
        if epoch - best_epoch >= config["patience"]:
            break
        if scheduler is not None:
            scheduler.step(score)
    return history, best_epoch, perf_counter() - started

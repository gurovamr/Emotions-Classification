"""Load a self-contained classifier checkpoint for CPU inference."""

import math
import torch

from src.models import BiGRUClassifier, TransformerClassifier
from src.text_input import UNK_ID, TextEncoder, collate_texts, tokenize


def load_neural_model(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    architectures = {"bigru": BiGRUClassifier, "transformer": TransformerClassifier}
    architecture = architectures.get(checkpoint["architecture"])
    if architecture is None:
        raise ValueError("Unsupported checkpoint architecture")
    model = architecture(**checkpoint["model_parameters"])
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    encoder = TextEncoder(**checkpoint["text_encoder"])
    return model, encoder, checkpoint["label_order"]


def load_classifier(checkpoint_path, *, temperature=None, detailed=False):
    """Return a callable mapping a sentence to its label and class probabilities."""
    if temperature is not None and (not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("Temperature must be finite and positive")
    model, encoder, labels = load_neural_model(checkpoint_path)

    @torch.inference_mode()
    def classify(text):
        tokens = encoder.encode(text).unsqueeze(0)
        lengths = torch.tensor([tokens.size(1)])
        logits = model(tokens, lengths).squeeze(0)
        probabilities = logits.softmax(dim=0)
        result = {
            "emotion": labels[probabilities.argmax().item()],
            "probabilities": dict(zip(labels, probabilities.tolist())),
        }
        if temperature is not None:
            result["calibrated_probabilities"] = dict(
                zip(labels, (logits.double() / temperature).softmax(dim=0).tolist())
            )
        if detailed:
            words = tokenize(text, encoder.tokenizer)
            ids = tokens.squeeze(0).tolist()
            result["tokenization"] = {
                "tokens": words[:encoder.max_length],
                "ids": ids,
                "unknown_count": ids.count(UNK_ID),
                "truncated": max(0, len(words) - encoder.max_length),
            }
        return result

    return classify


@torch.inference_mode()
def predict_neural_split(checkpoint_path, split, labels, batch_size=64):
    model, encoder, checkpoint_labels = load_neural_model(checkpoint_path)
    if list(checkpoint_labels) != list(labels):
        raise ValueError(f"Unexpected label order in {checkpoint_path}")
    predictions = []
    for start in range(0, len(split), batch_size):
        batch = split[start:start + batch_size]
        tokens, lengths, _ = collate_texts(
            [(encoder.encode(text), label) for text, label in zip(batch["text"], batch["label"])]
        )
        probabilities = model(tokens, lengths).softmax(dim=1)
        if not torch.allclose(probabilities.sum(dim=1), torch.ones(len(tokens))):
            raise ValueError(f"Invalid probabilities from {checkpoint_path}")
        predictions.extend(probabilities.argmax(dim=1).tolist())
    return predictions

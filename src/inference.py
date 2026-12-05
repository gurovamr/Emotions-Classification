"""Load a self-contained classifier checkpoint for CPU inference."""

import torch

from src.models import BiGRUClassifier, TransformerClassifier
from src.text_input import TextEncoder


def load_classifier(checkpoint_path):
    """Return a callable mapping a sentence to its label and class probabilities."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    architectures = {"bigru": BiGRUClassifier, "transformer": TransformerClassifier}
    architecture = architectures.get(checkpoint["architecture"])
    if architecture is None:
        raise ValueError("Unsupported checkpoint architecture")
    model = architecture(**checkpoint["model_parameters"])
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    encoder = TextEncoder(**checkpoint["text_encoder"])
    labels = checkpoint["label_order"]

    @torch.inference_mode()
    def classify(text):
        tokens = encoder.encode(text).unsqueeze(0)
        lengths = torch.tensor([tokens.size(1)])
        probabilities = model(tokens, lengths).softmax(dim=1).squeeze(0)
        return {
            "emotion": labels[probabilities.argmax().item()],
            "probabilities": dict(zip(labels, probabilities.tolist())),
        }

    return classify

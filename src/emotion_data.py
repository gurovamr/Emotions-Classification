"""Shared access to the official emotion dataset."""

from datasets import load_dataset

SEED = 42
DATASET_ID = "dair-ai/emotion"
DATASET_CONFIG = "split"
DATASET_REVISION = "cab853a1dbdf4c42c2b3ef2173804746df8825fe"


def load_emotion_splits():
    """Load the official splits and label metadata from a fixed Hub revision."""
    return load_dataset(DATASET_ID, DATASET_CONFIG, revision=DATASET_REVISION)

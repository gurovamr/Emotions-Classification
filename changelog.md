# Changelog

## Unreleased, since `43d7e75`

- Added `train_bigru.py` to train a bidirectional GRU on the official training split and select the checkpoint by validation macro F1. The full run saves a validation report, learning curves, confusion matrix, and best checkpoint in `results/bigru/`.
- Added reusable modules in `src/` for tokenization and padding, the BiGRU model, training and validation, and CPU inference from the saved checkpoint. The checkpoint contains the vocabulary and label order needed to classify new sentences.
- Added `notebooks/03_bigru.ipynb` to explain the model and display the saved results beside the TF-IDF baseline, including precision, recall, and F1 for love and surprise.
- Added `requirements.txt` and updated the setup instructions for Python 3.12 and the existing cluster virtual environment. PyTorch installation depends on the CPU or CUDA build.
- Updated Git exclusions for generated BiGRU results, model weights and local working files.

The class labels, official dataset splits, pinned revision, and baseline metrics are unchanged. Five normalized texts overlap between training and validation. The test split remains held back.

The Windows CPU smoke run completed on 128 training and 64 validation examples and verified inference from the saved checkpoint. Full validation results are pending the cluster run. Follow the [README](README.md#run-on-the-zhaw-cluster) to prepare the environment and run training.

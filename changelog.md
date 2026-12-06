# Changelog

## Unreleased, since `43d7e75`

- Reproduced the two T14 confidence diagnostics and recorded the exact token IDs, vocabulary coverage and official training class distributions.
- Added a grouped 159-row robustness challenge, 576 targeted augmentation rows, a frozen input manifest and an exact and normalized overlap audit.
- Added four CPU continuation experiments from the frozen T14 checkpoint to test augmentation and label smoothing, plus validation calibration and locked challenge evaluation after candidate selection.
- Added a restartable Windows runner, a robustness analysis notebook, and PNG and vector PDF figure generation. Full experiment results are generated locally.
- Extended Streamlit with optional adjusted-model comparison, validation-scaled confidence and detailed single-label text and clause predictions.
- Froze the held-out protocol and evaluated the five primary models and three T14 seeds on the official 2,000-example test split.
- Added the final evaluation notebook, reusable evaluator, machine-readable results, and PNG and vector PDF figures.
- Finalized the 12-run reproducibility analysis and exported seed comparison figures.
- Added a local CPU Streamlit app with cached models, T14 seed 42 by default, and four-model comparison.
- Added a from-scratch Transformer encoder, a configurable trainer with validation macro F1 checkpoint selection, and CPU inference from Transformer checkpoints.
- Finalized and executed the Transformer notebook using the original CPU checkpoint. Predictions on all 2,000 validation examples reproduced the saved aggregate and per-class metrics and confusion counts. Added 14 validation error examples and a comparison with the BiGRU and TF-IDF baseline.
- Recorded Transformer validation accuracy of 90.60%, macro F1 of 87.70% and weighted F1 of 90.62%. Epoch 15 supplied the checkpoint. Love F1 rose, while fear and surprise F1 fell relative to the BiGRU.
- Added T01–T11 experiment configurations and a CPU Slurm array that reuses the pinned offline dataset cache. The trainer supports inverse-frequency training weights and validation macro F1 scheduling.
- Executed the first-round optimization analysis with all 12 validation reports. T05 led on accuracy (91.35%), macro F1 (88.47%), and weighted F1 (91.34%).
- Completed the 18-configuration seed-42 optimization analysis and regenerated the presentation figures. T14 led validation macro F1 at 88.91% and T05 led accuracy at 91.35%.
- Added the eight-run CPU Slurm array for T00, T05, T13 and T14 with seeds 43 and 44. Added a reproducibility notebook and aggregation script that reuse seed 42 and select by mean validation macro F1 once all reports arrive.
- Added 13 presentation figures in PNG and vector PDF and a script that regenerates them from the pinned training split and saved validation reports.
- Added `train_bigru.py` to train a bidirectional GRU on the official training split and select the checkpoint by validation macro F1. The full run saves a validation report, learning curves, confusion matrix, and best checkpoint in `results/bigru/`.
- Added reusable modules in `src/` for tokenization and padding, the BiGRU model, training and validation, and CPU inference from the saved checkpoint. The checkpoint contains the vocabulary and label order needed to classify new sentences.
- Completed the ZHAW CPU training run and finalized `notebooks/03_bigru.ipynb` with learning curves, a baseline comparison, per-class metrics and 12 validation error examples. Validation macro F1 selected epoch 10 and early stopping ended training at epoch 14.
- Executed the BiGRU notebook locally in `emotions-dl`. CPU predictions on all 2,000 validation examples reproduced the saved metrics and confusion counts. Added eight CPU inference examples, including a sentence with mixed emotion cues.
- Recorded BiGRU validation accuracy of 89.10%, macro F1 of 87.10% and weighted F1 of 89.09%. The macro F1 gain over the TF-IDF baseline was 3.09 percentage points. Surprise F1 improved and love F1 declined.
- Added `requirements.txt` and updated the setup instructions for Python 3.12 and the existing cluster virtual environment. PyTorch installation depends on the CPU or CUDA build.
- Updated Git exclusions for generated BiGRU results, model weights and local working files.

The class labels, official dataset splits, pinned revision, and baseline validation metrics are unchanged. Five normalized texts overlap between training and validation.

The Windows CPU smoke run completed on 128 training and 64 validation examples. Follow the [README](README.md#reproduce-the-bigru-validation-analysis) to reproduce the completed analysis from the full checkpoint.

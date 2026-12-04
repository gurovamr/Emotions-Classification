# Emotions-Classification

This Advanced Deep Learning semester project compares a TF-IDF logistic regression
baseline with a future deep learning model on six emotion labels. The notebooks use
the official `split` configuration of [DAIR.AI Emotion](https://huggingface.co/datasets/dair-ai/emotion),
with 16,000 training, 2,000 validation and 2,000 test examples. The dataset loader pins
the Hub revision and reads label names from the dataset metadata.

## Run locally

From the repository root, create and activate the environment, then start Jupyter.

```bash
conda env create -f environment.yml
conda activate emotions-dl
python -m notebook
```

Run [data exploration](notebooks/01_data_exploration.ipynb) followed by the
[baseline](notebooks/02_baseline.ipynb), using the active environment's Python kernel.
The first run needs access to Hugging Face. Set `HF_HOME` before starting Jupyter if
you want to use a particular cache directory.

## Run on the ZHAW cluster

Use the checkout at `/cfs/earth/scratch/gurovmar/Emotions-Classification`.
Activate the project environment and run the notebooks on a scheduler-allocated CPU
compute node using the cluster's Jupyter service or these commands in the job.

```bash
cd /cfs/earth/scratch/gurovmar/Emotions-Classification
conda activate emotions-dl
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_baseline.ipynb
```

A GPU is unnecessary. If compute nodes have restricted internet access, populate
the Hugging Face cache ahead of time where network access is permitted, point
`HF_HOME` at the shared cache, and use `HF_HUB_OFFLINE=1` on the compute node.

## Evaluation protocol and outputs

- EDA uses training data for examples, class frequencies and length statistics.
  The integrity audit reports aggregate overlap across the official splits.
- Both classifiers fit on training data. Validation macro F1 selects the TF-IDF
  and logistic regression configuration. Accuracy, weighted F1 and class-level
  metrics provide context.
- Test scoring is off by default. After freezing model choices and the comparison
  protocol, set `RUN_FINAL_TEST = True` in the last baseline cell and run it.
  Test outputs use separate filenames.
- `results/baseline_validation.json` contains the grid, selected configuration,
  fit times, metrics and confusion counts. `results/baseline_validation_errors.csv`
  contains the analyzed validation examples. Figures are saved under `results/figures/`.
- Future models can use `src/emotion_data.py` to load the same data and
  `src/evaluation.py` to score predicted integer labels in the same label order.

The baseline approach was inspired by [Emotion-Detection](https://github.com/roshiiiz/Emotion-Detection).

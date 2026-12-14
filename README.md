# Emotions-Classification

Advanced Deep Learning semester project comparing TF-IDF logistic regression, BiGRU and a Transformer encoder trained from scratch for six-class emotion classification. The project evaluates sequence modeling, Transformer optimization, seed variation and held-out performance.

## Dataset and method

[DAIR.AI Emotion](https://huggingface.co/datasets/dair-ai/emotion), official `split` configuration: 16,000 training, 2,000 validation and 2,000 test examples. Labels: sadness, joy, love, anger, fear, surprise. The dataset revision and label order are pinned. Vocabulary and model fitting use training data; validation macro F1 selects configurations and checkpoints.

| Model | Representation |
| --- | --- |
| TF-IDF + logistic regression | Unigrams, C=2 |
| BiGRU | Learned embeddings, bidirectional GRU, masked mean pooling |
| Transformer T00 | Learned token/position embeddings, 2 encoder layers, 4 heads, masked mean pooling |
| Transformer T14 | T00 with optimized dropout, initial learning rate and scheduler |

Neural models use case-folded whitespace tokens, a training-only vocabulary and a maximum length of 64 tokens. See the [frozen evaluation protocol](FINAL_EVALUATION_PROTOCOL.md).

## Held-out results

| Model | Validation macro F1 | Test accuracy | Test macro F1 | Test weighted F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority | 8.68% | 34.75% | 8.60% | 17.92% |
| TF-IDF + logistic regression | 84.01% | 87.65% | 81.81% | 87.37% |
| BiGRU | 87.10% | 89.35% | 85.22% | 89.33% |
| Transformer T00 | 87.70% | 88.90% | 84.52% | 89.08% |
| Transformer T14 | 88.91% | 89.65% | 85.49% | 89.80% |

Neural primary comparisons use seed 42. T14 improves test macro F1 by 0.97 percentage points over T00. Across seeds 42–44, T14 test macro F1 is 85.63% ± 1.02 pp (sample SD).

## Transformer optimization and reproducibility

18 configurations were evaluated at seed 42. T14 led validation macro F1; T05 led validation accuracy. Four configurations were evaluated across three seeds:

| Configuration | Mean validation macro F1 ± sample SD |
| --- | ---: |
| T14 | 88.42% ± 0.42 pp |
| T13 | 88.26% ± 0.53 pp |
| T00 | 88.12% ± 0.45 pp |
| T05 | 87.89% ± 0.52 pp |

T14 was selected by mean validation macro F1. Its mean training duration was approximately 18% lower than T00. The small sample of seeds limits inference.

## Exploratory robustness extension

Four continuation experiments from T14 seed 42 test synthetic augmentation (576 rows) and label smoothing. A separate grouped challenge set contains 159 rows; 106 are locked evaluation rows. Candidate selection precedes locked evaluation. Temperature scaling is fitted on official validation data. See [notebook 08](notebooks/08_robustness_analysis.ipynb) and [saved results](results/robustness/).

## Repository and notebooks

| Notebook | Analysis |
| --- | --- |
| [01](notebooks/01_data_exploration.ipynb) | Dataset exploration and overlap audit |
| [02](notebooks/02_baseline.ipynb) | Classical baseline |
| [03](notebooks/03_bigru.ipynb) | BiGRU validation |
| [04](notebooks/04_transformer.ipynb) | Transformer validation |
| [05](notebooks/05_transformer_optimization.ipynb) | Hyperparameter comparisons |
| [06](notebooks/06_reproducibility.ipynb) | Seed comparison |
| [07](notebooks/07_final_evaluation.ipynb) | Held-out evaluation |
| [08](notebooks/08_robustness_analysis.ipynb) | Robustness and calibration |

`src/`: preprocessing, models, training, evaluation and inference. `configs/` and `scripts/`: experiment settings and execution. `results/`: saved metrics and figures. `app_presentation.py`: Streamlit interface.

## Run locally

From the repository root (CPU setup):

```powershell
conda env create -f environment.yml
conda activate emotions-dl
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m notebook
```

The first dataset load needs Hugging Face access or a populated cache. Model checkpoints are not included in the repository snapshot; place them at the paths in the frozen protocol or reproduce training. With checkpoints available, launch the interface using `python -m streamlit run app.py`.

See the [detailed reproduction guide](REPRODUCTION.md) for local and ZHAW cluster instructions, checkpoint paths, smoke tests and figure regeneration. See the [changelog](changelog.md) for development history.

## Limitations

Five distinct normalized texts overlap between training and validation; eleven overlap between training and test. Official splits are retained for comparability, but overlap may inflate scores. Class imbalance, short English texts and single-label annotations limit interpretation; neutral and mixed emotions are outside the label space. Robustness results use synthetic examples and a single continuation seed. Softmax confidence is not necessarily calibrated.

The baseline approach was inspired by [Emotion-Detection](https://github.com/roshiiiz/Emotion-Detection).

## References

- DAIR.AI Emotion, official dataset card and split metadata. [Dataset card](https://huggingface.co/datasets/dair-ai/emotion)
- Saravia et al. (2018). *CARER: Contextualized Affect Representations for Emotion Recognition*. EMNLP, 3687–3697. [ACL Anthology](https://aclanthology.org/D18-1404/)
- Cho et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP. [ACL Anthology](https://aclanthology.org/D14-1179/)
- Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS. [arXiv](https://arxiv.org/abs/1706.03762)
- Loshchilov and Hutter (2019). *Decoupled Weight Decay Regularization*. ICLR. [OpenReview](https://openreview.net/forum?id=Bkg6RiCqY7)

# Emotions-Classification

This Advanced Deep Learning semester project compares a TF-IDF logistic regression
baseline, a bidirectional GRU and a Transformer encoder on six emotion labels. The notebooks use
the official `split` configuration of [DAIR.AI Emotion](https://huggingface.co/datasets/dair-ai/emotion),
with 16,000 training, 2,000 validation and 2,000 test examples. The dataset loader pins
the Hub revision and reads label names from the dataset metadata.

See the [changelog](changelog.md) for changes since the baseline commit.

The project asks how much sequence modeling improves on a lexical baseline,
which Transformer changes improve validation macro F1 or reduce training time,
and whether those gains persist across seeds and on held-out text. Macro F1
gives each emotion equal weight despite uneven class support.

The labels are sadness, joy, love, anger, fear and surprise. TF-IDF uses the
vectorizer's default lowercasing and token pattern with training-fitted unigram
weights. The neural models case-fold and split on whitespace, use the first 64
tokens and map out-of-vocabulary words to an unknown ID. Vocabulary and model
weights come from the official training split.

## Launch Streamlit locally

Run from the repository root. For an existing `emotions-dl` environment, skip
the environment creation command. Place the three seed-42 neural checkpoints
at the paths listed in the frozen protocol. TF-IDF fits the frozen baseline
once per app process from the pinned training split, which requires a local
dataset cache or Hugging Face access on first use.

```powershell
conda env create -f environment.yml
conda activate emotions-dl
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
$env:HF_HOME = "$PWD/data/hf-cache"
python -m streamlit run app.py
```

The app defaults to T14 seed 42. Predictions run on CPU and the comparison
option shows the four classifiers on the same input. Confidence scores
describe model outputs and can be high on ambiguous or unfamiliar text.
The label set has no neutral or mixed-emotion category, and the models can
miss negation, sarcasm and cues in languages outside the English dataset.

## Repository map

| Path | Contents |
| --- | --- |
| `notebooks/` | Dataset exploration, model experiments, reproducibility and held-out evaluation |
| `src/` | Dataset access, preprocessing, models, training, metrics and inference |
| `configs/` and `scripts/` | Experiment configurations, Slurm launchers, evaluation and plotting |
| `results/` | Validation reports, held-out results and figures |
| `app.py` | Local Streamlit interface |

## Run locally

From the repository root, create and activate the environment, then start Jupyter.

```bash
conda env create -f environment.yml
conda activate emotions-dl
python -m pip install -r requirements.txt
python -m notebook
```

Run [data exploration](notebooks/01_data_exploration.ipynb) followed by the
[baseline](notebooks/02_baseline.ipynb), using the active environment's Python kernel.
The first run needs access to Hugging Face. Set `HF_HOME` before starting Jupyter if
you want to use a particular cache directory.

## Reproduce the BiGRU validation analysis

The full BiGRU training run is complete. The
[executed notebook](notebooks/03_bigru.ipynb) contains the learning curves,
validation comparison, per-class results, error examples and CPU inference.
To rerun it, put the transferred checkpoint at `results/bigru/best.pt`.
The validation JSON and plots are already in the repository.

From the repository root on Windows, use the existing environment and the pinned
dataset cache:

```powershell
conda activate emotions-dl
$env:HF_HOME = "$PWD/data/hf-cache"
$env:HF_HUB_OFFLINE = "1"
python -m nbconvert --to notebook --execute --inplace notebooks/03_bigru.ipynb
```

Use offline mode when the pinned dataset revision is already cached. For a
first download, leave `HF_HUB_OFFLINE` unset. The notebook reloads the saved
checkpoint and verifies the validation metrics and confusion counts on CPU.

| Validation metric | TF-IDF + logistic regression | BiGRU |
| --- | ---: | ---: |
| Accuracy | 88.15% | 89.10% |
| Macro F1 | 84.01% | 87.10% |
| Weighted F1 | 87.92% | 89.09% |

Macro F1 increased by 3.09 percentage points. Surprise F1 rose from 71.83%
to 86.06% on 81 validation examples. Love F1 fell from 79.27% to 78.43%
as precision declined despite higher recall.

## BiGRU smoke test on Windows

Run from the checkout in the activated local environment.

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python train_bigru.py --smoke
```

The smoke test trains one epoch on 128 training and 64 validation examples. It
writes to `results/bigru_smoke/` and checks CPU inference from the saved checkpoint.
If you already have the pinned dataset cached under `data/hf-cache`, set
`$env:HF_HOME = "$PWD/data/hf-cache"` before running the smoke test.

## Run on the ZHAW cluster

### Prepare the existing environment

Run from the cluster checkout on a host with package and Hugging Face access.
The project uses the existing Python 3.12 virtual environment.

```bash
source .venv/bin/activate
python -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version; print(sys.executable, sys.version)'
python -m pip install -r requirements.txt
```

For a GPU run, get the NVIDIA driver version for the target GPU nodes from the
cluster documentation or administrators. Compare it with NVIDIA's driver
requirements, then choose a compatible Linux / Pip / Python / CUDA build in the
PyTorch selector. Copy the wheel index URL from the selector's command.
[PyTorch installation selector](https://docs.pytorch.org/get-started/)
[NVIDIA driver compatibility](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html)

```bash
read -r -p "PyTorch CUDA wheel index URL: " PYTORCH_INDEX_URL
python -m pip install torch --index-url "$PYTORCH_INDEX_URL"
```

For a CPU-only run, use
`python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

### Verify before requesting GPU resources

Keep this cache dedicated to the pinned dataset revision so offline loading can
reuse it on compute nodes. Run these checks from the checkout in the activated
environment.

```bash
python -m pip check
python train_bigru.py --help
python -c 'import torch; assert torch.version.cuda is not None, "Install a CUDA PyTorch build"; print(torch.__version__, torch.version.cuda)'
export HF_HOME="$PWD/data/hf-cache-bigru"
python -c 'from src.emotion_data import load_emotion_splits; print(load_emotion_splits())'
HF_HUB_OFFLINE=1 python -c 'from src.emotion_data import load_emotion_splits; d=load_emotion_splits(); assert (len(d["train"]), len(d["validation"])) == (16000, 2000)'
```

The CUDA build check is for GPU runs. Device visibility is checked inside the
allocation.

### Train inside the compute allocation

From the checkout in an allocated GPU session or job, run the following.
The allocation settings come from the cluster's scheduler configuration.

```bash
source .venv/bin/activate
export HF_HOME="$PWD/data/hf-cache-bigru"
export HF_HUB_OFFLINE=1
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in this allocation"; print(torch.cuda.get_device_name(0)); print(torch.ones(1, device="cuda"))' &&
python -u train_bigru.py --device cuda
```

For a CPU allocation, use the same activation and cache exports, then run
`python -u train_bigru.py --device cpu`. For another run, pass a new path such as
`--output-dir results/bigru_repeat`.

To rerun the EDA and baseline notebooks on an allocated CPU node, use the same
activation and cache exports.

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
python -m nbconvert --to notebook --execute --inplace notebooks/02_baseline.ipynb
```

The completed ZHAW run used eight CPU threads. It took 411.21 seconds and
stopped at epoch 14. Validation macro F1 selected epoch 10. The run wrote
`validation.json`, `learning_curves.png`, `validation_confusion.png`, and
`best.pt` to `results/bigru/`. The JSON records the baseline comparison,
per-class metrics, epoch history, configuration, hardware, runtime and
parameter count.

The checkpoint bundles model weights, architecture parameters, vocabulary,
tokenizer settings, maximum input length and label order. Load it once to
classify multiple sentences on CPU.

```python
from src.inference import load_classifier

classify = load_classifier("results/bigru/best.pt")
print(classify("I can't believe how well that went today."))
```

## Transformer

The [executed Transformer notebook](notebooks/04_transformer.ipynb) explains the
architecture and reproduces the aggregate and per-class metrics and confusion
counts on all 2,000 validation examples. It includes the learning curves, 14
validation error examples, and CPU inference. To rerun the notebook locally,
place the checkpoint at `results/transformer/best.pt`. The validation JSON and
figures are tracked.

| Validation metric | TF-IDF + logistic regression | BiGRU | Transformer |
| --- | ---: | ---: | ---: |
| Accuracy | 88.15% | 89.10% | 90.60% |
| Macro F1 | 84.01% | 87.10% | 87.70% |
| Weighted F1 | 87.92% | 89.09% | 90.62% |

Validation macro F1 selected epoch 15 and early stopping ended training at
epoch 19. The Transformer used eight CPU threads and trained for 448.25 seconds.
Compared with the BiGRU, love F1 improved, fear and surprise F1 declined, and
overall macro F1 increased by about 0.60 percentage points on this seed.

The training defaults use 128-dimensional token and learned positional
embeddings, two encoder layers, four attention heads, a 256-dimensional
feed-forward network and dropout of 0.3. Run `python train_transformer.py --help`
for training options.

```powershell
conda activate emotions-dl
$env:HF_HOME = "$PWD/data/hf-cache"
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
python -m nbconvert --to notebook --execute --inplace notebooks/04_transformer.ipynb
```

### Windows CPU smoke test

```powershell
conda activate emotions-dl
$env:HF_HOME = "$PWD/data/hf-cache"
$env:HF_HUB_OFFLINE = "1"
python train_transformer.py --smoke
python train_transformer.py --smoke --experiment T07
```

Run from the repository root with the pinned revision already cached. The smoke
run uses one epoch on 128 training and 64 validation examples, checks finite
loss and gradients, and reloads the checkpoint for CPU inference. It writes to
`results/transformer_smoke/` for a custom run or
`results/transformer_smoke/T07/` for the named example. Each run requires a new
output directory. To repeat either smoke test, pass a fresh `--output-dir`.

### Transformer optimization on ZHAW Earth

The [experiment configuration](configs/transformer_experiments.json) defines
T01–T17. T00 is the completed reference. T01–T11 are the completed first round.
T05 (dropout 0.2) led that round with 91.35% validation accuracy, 88.47% macro F1,
and 91.34% weighted F1. T12–T17 combine dropout 0.2 with changes to the initial
learning rate, scheduler, and encoder width. Each variant uses seed 42, the original
20-epoch budget and four-epoch early stopping on validation macro F1. T09
changes both embedding and feed-forward dimensions as a joint capacity
experiment. T07 weights training cross-entropy by `N / (K * n_c)` using class
counts from the training split, with `N` examples, `K` classes and `n_c` examples
of class `c`. Validation cross-entropy stays unweighted. T08 uses
`ReduceLROnPlateau` on validation macro F1 in max mode with factor 0.5,
patience 1, absolute threshold 0, cooldown 0, minimum LR 0, and epsilon
1e-8. It reduces the learning rate after two consecutive non-improving epochs,
leaving time for training at the lower rate before early stopping. T08 records
the learning rate used for each epoch.

The array uses eight CPU cores, 8 GB of RAM and two hours per task on
`earth-3`, with at most two tasks running concurrently. The task index is the
numeric part of the experiment ID. [Slurm job array documentation](https://slurm.schedmd.com/job_array.html)

Pull the code, check the CPU environment and offline cache, and validate each
resolved configuration and the batch script from the cluster checkout.

```bash
cd /cfs/earth/scratch/gurovmar/Emotions-Classification
git switch main
git pull --ff-only origin main
source .venv/bin/activate
python -m pip check
export HF_HOME="$PWD/data/hf-cache-bigru"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -c 'import sys, torch; assert sys.version_info[:2] == (3, 12) and torch.__version__ == "2.15.0+cpu" and torch.version.cuda is None; print(sys.executable, torch.__version__)'
python -c 'from src.emotion_data import load_emotion_splits; d = load_emotion_splits(); assert (len(d["train"]), len(d["validation"])) == (16000, 2000); print(d)'
for task in {12..17}; do
    printf -v experiment 'T%02d' "$task"
    python train_transformer.py --experiment "$experiment" --print-config || break
done
bash -n scripts/train_transformer_experiments.slurm
mkdir -p logs/transformer_optimization
sbatch --test-only --array=12-17%2 scripts/train_transformer_experiments.slurm
```

Submit after the checks pass. Save the job ID for later monitoring sessions.

```bash
job_id=$(sbatch --parsable --array=12-17%2 scripts/train_transformer_experiments.slurm)
job_id=${job_id%%;*}
printf '%s\n' "$job_id" > logs/transformer_optimization/round2_job_id
squeue -r -j "$job_id"
```

To monitor T12, use array index 12 and follow its logs once it starts. Each
stdout log begins with its experiment ID. Press Ctrl+C to exit `tail`.

```bash
job_id=$(cat logs/transformer_optimization/round2_job_id)
squeue -j "${job_id}_12"
tail -F "logs/transformer_optimization/${job_id}_12.out" "logs/transformer_optimization/${job_id}_12.err"
```

Check for six `COMPLETED` tasks with exit code `0:0`, then aggregate. The
summary ranks completed runs and lists missing, incomplete, or failed runs.
Use the Slurm accounting and logs to diagnose runs interrupted before they
could write a final report or failure record.

```bash
source .venv/bin/activate
job_id=$(cat logs/transformer_optimization/round2_job_id)
sacct -X -j "$job_id" --format=JobID,State,ExitCode,Elapsed,AllocCPUS
python scripts/summarize_transformer_experiments.py --output-dir results/transformer_optimization/combined_summary
```

Each task writes `best.pt`, `validation.json`, `learning_curves.png`, and
`validation_confusion.png` to `results/transformer_optimization/<ID>/`. The
validation JSON includes the model and training settings, epoch history,
timing, counts, metrics and confusion matrix. A retry requires a fresh
directory. After confirming the old task has stopped, archive the failed
directory and resubmit its index. For example, to retry an incomplete T12
directory, run these commands from the same checkout.

```bash
mv results/transformer_optimization/T12 "logs/transformer_optimization/T12-${job_id}"
sbatch --parsable --array=12 scripts/train_transformer_experiments.slurm
```

After all runs have completed, publish the validation reports, figures and
summary files.

```bash
git add results/transformer_optimization/T{12..17}/{validation.json,learning_curves.png,validation_confusion.png} \
    results/transformer_optimization/combined_summary/{summary.csv,summary.json}
git diff --cached --stat
git commit -m "Add combined Transformer optimization validation results"
git push origin main
```

From Windows, pull the reports and run the
[optimization notebook](notebooks/05_transformer_optimization.ipynb). It reads
the reports directly and also runs when jobs are still pending. Copy each
selected checkpoint separately using the SSH destination you use for Earth.

```powershell
git switch main
git pull --ff-only origin main
conda activate emotions-dl
python -m nbconvert --to notebook --execute --inplace notebooks/05_transformer_optimization.ipynb
$earthLogin = Read-Host "Earth SSH destination (user@host or SSH alias)"
$experimentId = Read-Host "Selected experiment ID (T01–T17)"
$checkpointDir = "results/transformer_optimization/$experimentId"
scp "${earthLogin}:/cfs/earth/scratch/gurovmar/Emotions-Classification/$checkpointDir/best.pt" "$checkpointDir/best.pt"
```

### Transformer reproducibility

Across all 18 optimization runs, T14 led seed 42 with 88.91% validation macro
F1, followed by T13 at 88.88%. T05 led accuracy at 91.35%, compared with
91.05% for T13 and T14. Both scheduled runs improved fear and surprise F1
over T05. Each matched width increase lowered macro F1 and took longer.
See the [optimization analysis](notebooks/05_transformer_optimization.ipynb)
for the matched comparisons and training costs.

The reproducibility array runs T00, T05, T13 and T14 with seeds 43 and 44.
Tasks 0–7 correspond to those four configurations in order, with seed 43
followed by seed 44 for each one. The array permits two concurrent CPU
tasks on the same Earth configuration used for optimization. Each task
creates `results/reproducibility/<ID>/seed_<seed>/` with its checkpoint,
validation report and plots. Existing run directories are protected against
reuse. Seed 42 comes from the completed optimization reports.

On Earth, validate the offline environment, batch script and resolved runs
from the repository root.

```bash
cd /cfs/earth/scratch/gurovmar/Emotions-Classification
git switch main
git pull --ff-only origin main
source .venv/bin/activate
python -m pip check
export HF_HOME="$PWD/data/hf-cache-bigru"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -c 'import sys, torch; assert sys.version_info[:2] == (3, 12) and torch.__version__ == "2.15.0+cpu" and torch.version.cuda is None; print(sys.executable, torch.__version__)'
python -c 'from src.emotion_data import load_emotion_splits; d = load_emotion_splits(); assert (len(d["train"]), len(d["validation"])) == (16000, 2000)'
bash -n scripts/train_transformer_reproducibility.slurm
mkdir -p logs/reproducibility
(
    set -e
    for id in T00 T05 T13 T14; do
        for seed in 43 44; do
            test ! -e "results/reproducibility/$id/seed_$seed"
            python train_transformer.py --device cpu --experiment "$id" --reproducibility --seed "$seed" --print-config
        done
    done
    sbatch --test-only scripts/train_transformer_reproducibility.slurm
)
```

After the checks pass, submit and record the job ID.

```bash
(
    set -e
    job_id=$(sbatch --parsable scripts/train_transformer_reproducibility.slurm)
    job_id=${job_id%%;*}
    printf '%s\n' "$job_id" > logs/reproducibility/job_id
    squeue -r -j "$job_id"
)
```

Monitor the job and inspect task 0's logs after it starts. Press Ctrl+C to
exit `tail`. After eight tasks complete with exit code `0:0`, aggregate
the validation reports.

```bash
job_id=$(cat logs/reproducibility/job_id)
squeue -r -j "$job_id"
tail -F "logs/reproducibility/${job_id}_0.out" "logs/reproducibility/${job_id}_0.err"
sacct -X -j "$job_id" --format=JobID,State,ExitCode,Elapsed,AllocCPUS
.venv/bin/python scripts/summarize_transformer_reproducibility.py --output results/reproducibility/summary.json
```

From the Windows checkout, copy completed runs to fresh local directories.
The transfer includes their checkpoints. Recompute the summary and execute
the [reproducibility notebook](notebooks/06_reproducibility.ipynb) to export
PNG and PDF figures under `results/reproducibility/figures/`.

```powershell
git switch main
git pull --ff-only origin main
conda activate emotions-dl
$earthLogin = Read-Host "Earth SSH destination (user@host or SSH alias)"
$remote = "${earthLogin}:/cfs/earth/scratch/gurovmar/Emotions-Classification/results/reproducibility"
foreach ($id in 'T00', 'T05', 'T13', 'T14') {
    $local = "results/reproducibility/$id"
    New-Item -ItemType Directory -Force $local | Out-Null
    foreach ($seed in 43, 44) {
        $name = "seed_$seed"
        if (Test-Path "$local/$name/validation.json") { continue }
        if (Test-Path "$local/$name") { throw "Local directory already exists: $local/$name" }
        $staging = "$local/.transfer-$name-$([guid]::NewGuid().ToString('N'))"
        scp -r "$remote/$id/$name" $staging
        if ($LASTEXITCODE -ne 0) { throw "Transfer failed for $id $name" }
        if (!(Test-Path "$staging/validation.json")) { throw "Missing validation report for $id $name" }
        Move-Item -LiteralPath $staging -Destination "$local/$name"
    }
}
python scripts/summarize_transformer_reproducibility.py --output results/reproducibility/summary.json
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=emotions-dl notebooks/06_reproducibility.ipynb
```

The summary reports individual validation scores, means, sample standard
deviations and training durations. Final selection requires all 12 reports
and uses the highest mean validation macro F1. Exact ties favor lower macro
F1 variability, then lower mean training duration. The notebook discusses
small gaps alongside matched seed variation and training time.

| Configuration | Validation macro F1, mean ± sample SD |
| --- | ---: |
| T14 | 88.42% ± 0.42 pp |
| T13 | 88.26% ± 0.53 pp |
| T00 | 88.12% ± 0.45 pp |
| T05 | 87.89% ± 0.52 pp |

T14 improves mean macro F1 over T00 by 0.30 percentage points and reduces
mean training duration by about 18%. T05 led seed 42 in the first optimization
round and fell below T00 on average across the three seeds. These comparisons
describe the observed runs. Three seeds provide limited evidence about the
sampling distribution of the performance gaps.

### Presentation figures

The [presentation figures](results/presentation_figures/) include 300-DPI PNG
and vector PDF versions. Regenerate them from the repository root after pulling
new reports. The ranking and cost plots include completed runs from both rounds,
and the model comparison uses the highest validation macro F1 among those runs.
Learning rate and dropout sensitivity use the isolated first-round changes.
The class distribution reads the pinned training split.

```powershell
conda activate emotions-dl
$env:HF_HOME = "$PWD/data/hf-cache"
$env:HF_HUB_OFFLINE = "1"
$env:HF_DATASETS_OFFLINE = "1"
python scripts/generate_presentation_figures.py
```

## Evaluation protocol and outputs

- EDA uses training data for examples, class frequencies and length statistics.
  The integrity audit reports aggregate overlap across the official splits.
- All classifiers fit on training data. Validation macro F1 selects the TF-IDF
  and logistic regression configuration and the best BiGRU and Transformer epochs. Accuracy, weighted F1 and class-level
  metrics provide context.
- The official training and validation splits share five distinct texts after
  case-folding and collapsing whitespace. All runs retain the official splits,
  so validation metrics may be optimistic.
- The [frozen protocol](FINAL_EVALUATION_PROTOCOL.md) specifies the held-out
  comparison, checkpoint paths, deployment choice and error sampling rule.
- `results/baseline_validation.json` contains the grid, selected configuration,
  fit times, metrics and confusion counts. `results/baseline_validation_errors.csv`
  contains the analyzed validation examples. Figures are saved under `results/figures/`.
- Future models can use `src/emotion_data.py` to load the same data and
  `src/evaluation.py` to score predicted integer labels in the same label order.

The baseline approach was inspired by [Emotion-Detection](https://github.com/roshiiiz/Emotion-Detection).

## Reproduce the final evaluation

With the frozen checkpoints in place, run from the repository root. The script
fits the two classical references on the training split and evaluates the
pretrained project checkpoints in inference mode on CPU. The notebook reads the
saved results and displays the metrics, confusion counts and selected errors.

```powershell
conda activate emotions-dl
$env:HF_HOME = "$PWD/data/hf-cache"
python -m scripts.evaluate_final
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=emotions-dl notebooks/07_final_evaluation.ipynb
```

## Held-out results

| Primary model | Validation macro F1 | Test accuracy | Test macro F1 | Test weighted F1 | Test errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority | 8.68% | 34.75% | 8.60% | 17.92% | 1,305 |
| TF-IDF + logistic regression | 84.01% | 87.65% | 81.81% | 87.37% | 247 |
| BiGRU, seed 42 | 87.10% | 89.35% | 85.22% | 89.33% | 213 |
| Transformer T00, seed 42 | 87.70% | 88.90% | 84.52% | 89.08% | 222 |
| Transformer T14, seed 42 | 88.91% | 89.65% | 85.49% | 89.80% | 207 |

Across seeds 42–44, T14 averaged 89.80% accuracy (0.15 pp sample SD),
85.63% macro F1 (1.02 pp) and 89.93% weighted F1 (0.21 pp). Seed 42
remains the deployment checkpoint under the frozen protocol.

Macro F1 fell from validation to test by 1.88–3.42 percentage points across
the four trainable primary models. T14's test macro F1 was 0.97 points higher
than T00's. T14 confused joy with love 39 times and love with joy 26 times.
It also labeled 22 sadness examples as anger. Surprise accounted for 66 of
2,000 test examples and had T14's lowest class F1 at 72.11%. Joy accounted
for 695 examples and reached 91.72% F1. The class imbalance explains why
weighted F1 can obscure weaker performance on smaller classes.

Short English Twitter-derived texts and a single label per example limit
what these test scores say about longer documents, other domains and texts
with several plausible emotions. The five normalized training–validation
overlaps further limit interpretation of the validation scores.

The [final notebook](notebooks/07_final_evaluation.ipynb) shows per-class
metrics, raw confusion counts and representative errors. Download the
[machine-readable metrics](results/final_evaluation/metrics.json) and
[PNG and vector PDF figures](results/final_evaluation/figures/).

Future work could audit duplicates across splits, evaluate document-level and
out-of-domain emotion cues, and measure calibration on separate held-out data.

## Exploratory robustness extension

T14 predicted joy for “i dont like jogging” (70.67%) and for a sentence about
criticism, relief and support (99.98%). Both are development diagnostics. The
first expresses dislike without a clear six-class target. The second contains
relief and a description of support. The whitespace tokenizer maps
**jogging** and **critic** to unknown ID 1. **dont** is in vocabulary and
**don't** is unknown. Of 48 official training rows containing **relieved**,
44 are labeled joy. The vocabulary and training counts describe what T14
sees. They do not establish which words drove either prediction.

### Data and experimental protocol

- [Challenge CSV](robustness_data/challenge.csv) has 159 rows in 51 groups.
  Development has 53 rows, with 48 single-label rows. The locked evaluation
  has 106 rows, with 96 single-label rows. The 36 authored contrast pairs
  each have two surface variants in the same split. Mixed, ambiguous and
  neutral rows have no single-label target. Transition examples receive a
  target when the sentence clearly foregrounds one emotion.
- [Augmentation CSV](robustness_data/augmentation.csv) expands 72 independent
  sentence frames across eight contexts with seed 42, for 576 additional
  rows and 96 per label. Topics include negation, activities, context and
  emotional transitions. Equal added counts give the largest proportional
  increase to the rarest original classes. Training keeps all 16,000
  official rows and uses the existing case-folded whitespace tokenizer,
  vocabulary and sequence length. The 17.50% unknown-token rate
  (1,570 of 8,972 tokens) is a substantial limit on coverage.
- [Manifest](robustness_data/manifest.json) freezes the CSVs and their
  authored sources. Regenerate them with `python -m src.robustness_data`.
  The [audit](robustness_data/audit.json) records token IDs, training
  examples, class counts and hashes. The overlap check case-folds text,
  applies Unicode NFKC, removes apostrophes and treats other punctuation
  as token boundaries. It found zero exact or normalized augmentation
  duplicates and zero intersections with official training, official
  validation, development and locked evaluation. Surface variants account
  for the 24 and 48 intentional within-split normalized duplicates.
- Each [configuration](configs/robustness.json) starts from the same frozen
  T14 seed-42 weights with a fresh AdamW optimizer, learning rate 0.0001,
  weight decay 0.01, batch size 64, dropout 0.2, up to five epochs and
  patience two. T18A and T18C use original data and repeat a deterministic
  sample of 576 original rows per epoch. T18B and T18D append the 576 synthetic
  rows. Both conditions therefore use 259 updates per epoch. T18C and T18D
  use 0.1 label smoothing. Actual update totals can differ with early stopping.
- Official validation macro F1 selects each run's best epoch. Candidate
  selection requires validation macro F1 within one percentage point of
  T14, then favors higher development macro F1 and lower raw validation
  negative log-likelihood. If no eligible candidate strictly improves on
  T14's development macro F1, T14 is retained. The evaluator freezes this
  choice before running predictions on the locked split. The official test
  split is outside this experiment.
- Temperature scaling fits one positive scalar per model by minimizing
  official validation negative log-likelihood. It changes confidence and
  preserves predicted class and ranking. Label smoothing may reduce
  confidence and cannot identify secondary emotions. The validation calibration
  comparison uses the same data used to fit the scalar. Confidence on
  mixed and neutral text is descriptive because outputs sum to one across
  the six labels. The synthetic design, repeated frames, single seed and
  annotation judgments limit real-world conclusions.

### Run on Windows

Keep the original T14 seed-42 checkpoint at
`results/transformer_optimization/T14/best.pt`. Its SHA-256 must match the
configuration. The runner uses the existing `emotions-dl` Conda environment
and CPU PyTorch. It uses `data/hf-cache` unless `HF_HOME` is already set.
Use `-Offline` when the pinned dataset revision is already cached.

```powershell
Set-Location 'C:\Users\gurov\coding_projects\Emotions-Classification'
git pull --ff-only origin main
.\scripts\run_robustness_local.ps1 -CpuThreads 2 -Offline
```

Add `-Smoke` for one epoch of three updates in each arm, with 192 official
validation examples. The smoke run uses an isolated output directory and
stops before locked evaluation. The full runner stops on failure. Rerunning
the same command verifies and skips completed arms and restarts incomplete
arms from T14. Use `-OutputDirectory` for a separate run.

In `results/robustness/`, expect `preflight.json`, timestamped `logs/`,
and `T18A/` through `T18D/` with `best.pt`, `report.json`, and
`learning_curves.png` in each. After aggregation it also contains
`selection.json`, `summary.json`, six figures in both PNG and vector PDF
under `figures/`, and `08_robustness_analysis.executed.ipynb`. The
[analysis notebook](notebooks/08_robustness_analysis.ipynb) can also be
opened before full results are available.

### Streamlit comparison

```powershell
conda activate emotions-dl
$env:HF_HOME = "$PWD/data/hf-cache"
$env:HF_HUB_OFFLINE = "1"
python -m streamlit run app.py
```

After aggregation, the app offers the robustness-adjusted model and
side-by-side comparison when an adjusted model was selected. Use the
calibration checkbox for raw and validation-scaled scores. Detailed text
analysis shows token IDs, unknown counts, alternative labels and a separate
distribution for each detected clause alongside the full-text result.
Set `EMOTION_ROBUSTNESS_RESULTS` before launch if the runner used a custom
output directory.

## References

- DAIR.AI Emotion, official dataset card and split metadata. [Dataset card](https://huggingface.co/datasets/dair-ai/emotion)
- Saravia et al. (2018). *CARER: Contextualized Affect Representations for Emotion Recognition*. EMNLP, 3687–3697. [ACL Anthology](https://aclanthology.org/D18-1404/)
- Cho et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP. [ACL Anthology](https://aclanthology.org/D14-1179/)
- Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS. [arXiv](https://arxiv.org/abs/1706.03762)
- Loshchilov and Hutter (2019). *Decoupled Weight Decay Regularization*. ICLR. [OpenReview](https://openreview.net/forum?id=Bkg6RiCqY7)

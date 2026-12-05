# Held-out emotion classification protocol

Use the official 16,000 training, 2,000 validation and 2,000 test examples
from `dair-ai/emotion`, configuration `split`, revision
`cab853a1dbdf4c42c2b3ef2173804746df8825fe`. Keep the dataset label order
and the training preprocessing for each model.

| Primary comparison | Frozen source |
| --- | --- |
| Majority | Most frequent class in the training split |
| TF-IDF + logistic regression | Unigrams, min_df=2, C=2, lbfgs, max_iter=1000, random_state=42, fitted on the training split |
| BiGRU, seed 42 | `results/bigru/best.pt` |
| Original Transformer T00, seed 42 | `results/transformer/best.pt` |
| Optimized Transformer T14, seed 42 | `results/transformer_optimization/T14/best.pt` |

T14 was selected by mean validation macro F1 over seeds 42–44. Its seed 42
checkpoint is fixed for deployment. Also score
`results/reproducibility/T14/seed_43/best.pt` and
`results/reproducibility/T14/seed_44/best.pt` on the same test split. Report
mean and sample standard deviation for the three aggregate metrics across
T14 seeds. Treat the seed comparison as descriptive.

Report accuracy, macro F1, weighted F1, per-class precision, recall and F1,
raw confusion counts and error counts. Compare validation with test by
configuration and seed. For each trainable primary model, illustrate its
three most frequent off-diagonal confusions using the first test row for
each pair in dataset order. Break count ties in dataset label order.
Keep the five normalized training–validation overlaps and document them as
a limitation of the official split. Test results do not inform model,
checkpoint, preprocessing or hyperparameter changes.

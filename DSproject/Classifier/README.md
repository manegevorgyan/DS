# BL-8 assay classification and transfer

The main workflow is [Complete_Assay_Experiments.ipynb](Complete_Assay_Experiments.ipynb). It contains the loading, splitting, training, evaluation, and visualization code directly in notebook cells and does not import `train.py`.

The analysis uses **ChIP-seq and DNase-seq only**, comparing Logistic Regression and Random Forest with unweighted and balanced class weights. Revoked is the positive class (`1`); released is the negative class (`0`). The question is whether quality-related patterns learned within one assay generalize to another.

## Inputs and setup

Required input files are `DSproject/BL-8.csv` and `DSproject/fastq_samples_meta.csv`, relative to the Python workspace root. The metadata join matches `accession` to `Accession` and extracts experiment IDs from `Dataset`. Missing or conflicting experiment mappings fail validation.

The eight predictive features are:

```text
hsHSR_28  mmHSR_882  mmLM_343  mmLM_363
mmLM_540  mmLM_543  mmHSR_1865  mmHSR_2365
```

Identifiers, assay, organism, and status are not predictors. This uses BL-8 rather than the QC-34 representation proposed in the exposé. Dataset reference: [Röchner et al., Zenodo](https://zenodo.org/records/18324916).

From the Python workspace root, install dependencies into the existing environment:

```sh
DSproject/venv/bin/python -m pip install -r DSproject/Classifier/requirements.txt
DSproject/venv/bin/python -m jupyterlab
```

Open the notebook and select the `DSproject/venv` interpreter/kernel. VS Code can use that interpreter directly without launching JupyterLab separately. Run cells in order, starting from a fresh kernel.


## Experiment-aware partitions

Samples are grouped **only by experiment ID**. `leakage_group` is a copy of `experiment_id`; feature equality does not combine experiments. Donor-level separation is not enforced.

`make_splits()` approximately stratifies on assay and status jointly. It takes the first split from a seeded five-fold `StratifiedGroupKFold` to reserve about 20% for testing. A four-fold grouped split divides the remaining development samples into approximately 60% training and 20% validation, measured against the full dataset.

This is one fixed split, not full cross-validation. Whole experiments stay together globally, including across assays, so proportions are approximate. Checks verify experiment separation and both classes in every assay/partition. The seed is `42`; all methods share each target assay's reserved test samples.

## Preprocessing and models

| Model | Training-fitted preprocessing | Explicit settings |
|---|---|---|
| Logistic Regression | Median imputation, log1p counts, standardization | `C=1.0`, `max_iter=100`, `random_state=42` |
| Random Forest | Median imputation | 150 trees, `min_samples_leaf=2`, `random_state=42`, `n_jobs=-1` |

Each model compares `class_weight=None` with `class_weight='balanced'`. Weights are calculated from training labels only. No oversampling or hyperparameter search is implemented. Check any convergence warnings from Logistic Regression; 100 iterations do not guarantee convergence.

The decision threshold maximizes F1 on source validation samples only. Test data never fit preprocessing or select thresholds. Threshold-based precision, recall, F1, and confusion counts are reported, along with F1 at 0.5. Average precision (`pr_auc_ap`, non-interpolated PR-AUC) and ROC-AUC use prediction scores rather than a selected threshold.

## Notebook workflow

1. Sections 1–5 load data, display assay counts/prevalence, group by experiment, and summarize/plot the partitions. The earlier feature-distribution plots have been removed.
2. Sections 6–8 define pipelines, threshold selection, metrics, and fit/evaluation helpers.
3. Section 9 trains and validates on one assay and tests on that same assay. `within_predictions` stores the labels and scores used for its ROC plots.
4. Section 10 reuses those pipelines and thresholds for ChIP-seq → DNase-seq and DNase-seq → ChIP-seq. Its ROC plots use stored `cross_predictions`, without retraining or recomputing scores.
5. Section 11 excludes the target from training and validation. With only two assays this leaves one source, making the results equivalent to cross-assay evaluation. It reuses the fitted models rather than providing an independent multi-source experiment.
6. Sections 12–15 show AP bar charts, transfer heatmaps, weighting comparisons, PR/ROC curves, confusion matrices, forest impurity importance, and Logistic Regression coefficients.
7. Section 16 saves results and checks completeness.

The default notebook run fits **8 unique models** and reports **24 evaluations**: 8 within-assay, 8 cross-assay, and 8 equivalent excluded-target evaluations. The duplicate settings must not be treated as independent evidence.

Rerunning the within-assay training cell resets its in-memory containers and retrains the models. Rerun downstream evaluation and saving cells afterward to avoid mixing results from different runs.

## Results and saved files

`source_models` contains fitted pipelines, thresholds, source groups, and validation metrics. `within_results`, `cross_results`, and `multi_results` contain evaluation summaries; the corresponding prediction lists contain sample labels and scores needed to reconstruct curves. Combined tables are named `all_results` and `all_predictions`.

The final cell writes the following files under `OUTPUT`, replacing files with the same names when rerun:

| File | Contents |
|---|---|
| `metrics.csv` | Metrics, confusion counts, thresholds, source/target, model variant, sample counts, and test prevalence |
| `test_predictions.csv` | Per-sample labels, probabilities, predictions, and evaluation identifiers |
| `split_manifest.csv` | Sample metadata, experiment ID, grouping ID, and partition |
| `split_summary.csv` | Samples, positives, experiment counts, and positive percentages by assay/partition |
| `validation_metrics.csv` | Validation metrics and thresholds; excluded-target entries repeat the reused source models |
| `run_config.json` | Seed, trees, features, assays, variants, package versions, input hashes, and split/threshold rules |

The JSON documents the run but is not automatically read as a configuration file. It does not record every classifier hyperparameter; inspect the model-definition cell for the complete settings. The notebook does not save fitted model files or standalone figures. Models remain in kernel memory; displayed figures can be retained by saving the notebook.

## Interpretation limits

Compare transfer results against the within-assay baseline for the same target. Target class prevalence is the no-skill AP reference, and differing prevalences affect comparisons. Validation-selected thresholds may transfer poorly even when ranking performance is useful.

This analysis uses one split without confidence intervals. Assay and organism composition can both affect results, and importance/coefficient plots do not establish causal explanations. Model selection using final test scores would require another independent evaluation set.

## Alternative script and checks

`train.py` and `Training_and_Testing.ipynb` are separate earlier entry points. The script reads `data/experiment_groups.csv` instead of joining raw metadata, saves models under its results directory, and uses Logistic Regression `max_iter=3000` rather than this notebook's `100`. It also refits models for the equivalent excluded-target setting. Results from these entry points should not be assumed identical.

From the workspace root:

```sh
DSproject/venv/bin/python -m unittest discover -s DSproject/Classifier -p test_leakage.py
```

The tests cover the script's experiment-only grouping, reproducible experiment-disjoint splits, and training-only preprocessing. They do not execute every notebook cell.

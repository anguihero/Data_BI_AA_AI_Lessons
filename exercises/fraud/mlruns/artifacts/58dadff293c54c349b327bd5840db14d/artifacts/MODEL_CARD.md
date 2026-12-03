# Model card: lightgbm

- **MLflow run:** `58dadff293c54c349b327bd5840db14d` (experiment `credit-card-fraud-detection-en`)
- **Data:** kaggle_creditcard, version `7649ec4b2fc7`: 284,807 rows, 283,726 after removing 1081 exact duplicates
- **Split:** 70/15/15, stratified and grouped by near-duplicates, seed 42; temporal check in section 9
- **Code:** commit `c23b5f1` (uncommitted changes: True), `src/` hash `30b0f77d2f67`
- **Training device:** LightGBM=cpu, scikit-learn=cpu
- **Intended use:** prioritize transactions for human review. Do not use it to block transactions automatically without review, nor as a calibrated probability.

## Test performance (threshold: probability 0.844, logit 1.6851; chosen on val)

| Metric | Value (95% CI) |
|---|---|
| pr_auc | 0.855 (95% CI 0.777-0.929) |
| roc_auc | 0.986 (95% CI 0.971-0.997) |
| f1 | 0.877 (95% CI 0.813-0.933) |
| precision | 0.966 (95% CI 0.918-1.000) |
| recall | 0.803 (95% CI 0.704-0.887) |
| specificity | 0.99995 (95% CI 0.99988-1.00000) |
| mcc | 0.881 (95% CI 0.823-0.934) |

- Alerts on test: 59 out of 42,720 transactions; frauds detected: 57 out of 71.
- False positives: 2 (0.005% of legitimate transactions); missed frauds: 14.
- Versus logistic regression (baseline): +0.1598 PR-AUC (95% CI +0.0804 to +0.2430).
- Temporal split: PR-AUC 0.754 (95% CI 0.637-0.858).

## Limitations

- `V1`-`V28` are PCA components that the provider fitted on the full dataset (minor, irreversible leakage) and they are not interpretable.
- Two days of 2013 data: no evidence about temporal drift, seasonality or present-day adversarial fraud.
- No card or customer identifier: entity leakage was not assessed and no behavioral features were used.
- Calibration on test: mean probability 0.192% versus an actual rate of 0.166% (ratio 1.15); the intermediate zone (p between 0.1 and 0.9) holds 37 transactions, with 12.4 expected frauds and 4 observed. Recalibrate on `val` before interpreting the outputs as probabilities.
- Hour features: the model relies on them heavily (SHAP), but removing them changes PR-AUC by -0.010 (95% CI -0.028 to +0.003) on val, by +0.037 (95% CI +0.014 to +0.068) on the temporal val and by +0.012 (95% CI -0.000 to +0.027) on the temporal test. There is no evidence that they generalize; they are candidates for removal in the next iteration.
- No protected attributes: fairness across groups of people cannot be assessed with this data.
- Reasonable fixed hyperparameters, no search: performance may improve with tuning on val or with cross-validation.
- Grouping by near-duplicates (same `V1`-`V28` and `Amount`) only approximates grouping by card.
- SMOTE (if the model uses it) interpolates the binary flags and the cyclic hour: it generates unrealistic synthetic frauds in those features.
- `test` had already been opened by a discarded development run (see the note in section 6): it is not strictly untouched.
- LightGBM is deterministic with `deterministic=True` and the same number of threads; with a different thread count the figures may vary slightly.

## Artifacts

- ONNX (`model_files/model.onnx`): the input is one `float32` `[N, 1]` column per feature in `src.features.MODEL_FEATURES`. Outputs: `label` (at 0.5) and `probabilities`.
- joblib and MLflow native model (`skops`; its *pyfunc* returns `predict_proba`).
- `model_files/decision_threshold.json` with the decision rule.

## How to make decisions with the threshold

Compute the features with `src.features.add_features`, get `probabilities[:, 1]` and flag fraud when it is greater than or equal to `threshold_probability`, stored in `decision_threshold.json`. Do **not** use the ONNX `label` output or `predict()`: both cut at 0.5. If the threshold sits above the `float32` resolution near 1, in ONNX it amounts to requiring probability 1. The measured decision agreement is in `model_files/onnx_validation.json`.

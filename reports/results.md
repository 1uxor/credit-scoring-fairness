# Results Summary

## Dataset

- 307,511 loan applications, 8.07% default rate
- 42 features (11 classic + 22 alternative + 9 encoded categoricals)
- Thin-file borrowers: 44,020 (14.3%) — no credit bureau history
- Thin-file default rate: 10.3% vs 7.7% for bureau-history borrowers
- Train/Val/Test split: 215,257 / 46,127 / 46,127 (stratified, seed=42)

## Model Performance – Test Set

### Overall

| Model | AUC | Gini | KS | Brier |
|-------|-----|------|----|-------|
| Logistic Regression | 0.7540 | 0.5080 | 0.3880 | 0.0682 |
| LightGBM | 0.7712 | 0.5424 | 0.4089 | 0.1867 |
| XGBoost | 0.7703 | 0.5406 | 0.4063 | 0.1844 |

### Thin-File Borrowers

| Model | AUC | Gini | KS | Brier |
|-------|-----|------|----|-------|
| Logistic Regression | 0.7286 | 0.4571 | 0.3412 | 0.0839 |
| LightGBM | 0.7542 | 0.5084 | 0.3900 | 0.2322 |
| XGBoost | 0.7519 | 0.5037 | 0.3905 | 0.2300 |

### Bureau-History Borrowers

| Model | AUC | Gini | KS | Brier |
|-------|-----|------|----|-------|
| Logistic Regression | 0.7571 | 0.5142 | 0.3938 | 0.0656 |
| LightGBM | 0.7729 | 0.5457 | 0.4097 | 0.1792 |
| XGBoost | 0.7723 | 0.5447 | 0.4084 | 0.1769 |

### After Isotonic Calibration

| Model | AUC | Gini | KS | Brier |
|-------|-----|------|----|-------|
| Logistic (calibrated) | 0.7537 | 0.5074 | 0.3853 | 0.0682 |
| LightGBM (calibrated) | 0.7710 | 0.5419 | 0.4077 | 0.0669 |
| XGBoost (calibrated) | 0.7702 | 0.5405 | 0.4057 | 0.0671 |

## Fairness Metrics (at ~80% acceptance rate target)

### By Thin-File Status

| Model | DPD | EOD | Accept (Bureau) | Accept (Thin-file) | FRR (Bureau) | FRR (Thin-file) |
|-------|-----|-----|----------------|-------------------|-------------|----------------|
| Logistic | 0.0684 | 0.0625 | 80.9% | 74.1% | 16.4% | 22.7% |
| LightGBM | 0.1006 | 0.0921 | 81.4% | 71.3% | 15.7% | 24.9% |
| XGBoost | 0.0990 | 0.1008 | 81.4% | 71.5% | 15.7% | 24.6% |

### By Gender

| Model | DPD | EOD | Accept (Female) | Accept (Male) |
|-------|-----|-----|----------------|--------------|
| Logistic | 0.3425 | 0.6106 | 84.3% | 71.6% |
| LightGBM | 0.2788 | 0.6517 | 84.1% | 72.1% |
| XGBoost | 0.3416 | 0.6436 | 84.2% | 71.9% |

### By Age Group

| Model | DPD | EOD | Accept (<30) | Accept (30-45) | Accept (45-60) | Accept (60+) |
|-------|-----|-----|-------------|---------------|---------------|-------------|
| Logistic | 0.3017 | 0.3835 | 60.2% | 78.2% | 86.7% | 90.4% |
| LightGBM | 0.2730 | 0.3997 | 65.4% | 76.4% | 86.0% | 92.7% |
| XGBoost | 0.2805 | 0.3952 | 64.7% | 76.5% | 86.0% | 92.8% |

## ThresholdOptimizer Mitigation (LightGBM, Thin-File)

| Metric | Before | After |
|--------|--------|-------|
| DPD | 0.1006 | 0.0015 |
| EOD | 0.0921 | 0.0291 |
| Accuracy | — | 0.7127 |
| Balanced Accuracy | — | 0.7003 |

## Top Features (SHAP – LightGBM)

The most influential features by mean absolute SHAP value:
1. EXT_SOURCE_2
2. EXT_SOURCE_3
3. EXT_SOURCE_1
4. AMT_CREDIT
5. AGE_YEARS

## Key Conclusions

1. LightGBM achieves the best AUC (0.771) but requires SHAP for interpretability.
2. All models show a 1.9–2.5 AUC-point degradation on thin-file borrowers.
3. Thin-file borrowers face 9.2 pp higher false rejection rates under LightGBM.
4. Logistic regression is inherently fairer (DPD 0.068 vs 0.101) but less accurate.
5. ThresholdOptimizer reduces thin-file DPD from 0.101 to 0.002 with moderate accuracy cost.

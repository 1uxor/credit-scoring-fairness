# Explainable and Fair Credit Default Prediction for SME-like Borrowers

> **Research question:** *Can machine learning credit scoring improve default prediction for thin-file borrowers without creating new forms of financial exclusion?*

## Context

This project benchmarks traditional scorecard methods against gradient boosting models on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset. We define **thin-file borrowers** (applicants with no credit bureau history) as a proxy for underserved SMEs and measure the performance–interpretability–fairness trade-off across three models.

## Data

- **Source:** Kaggle Home Credit Default Risk competition
- **Files used:** `application_train.csv`, `bureau.csv`, `previous_application.csv`, `installments_payments.csv`
- **Size:** 307,511 loan applications, 8.07% default rate
- **Thin-file borrowers:** 44,020 (14.3%) — applicants with zero records in `bureau.csv`

Data is not included in this repository. See [Reproduce](#reproduce) below.

## Method

1. **Feature engineering** (42 features): classic credit ratios (credit/income, annuity/income), applicant demographics, plus alternative data — external scores (EXT_SOURCE 1/2/3), bureau aggregates, previous application history, installment payment behaviour.
2. **Models:**
   - **Logistic Regression** scorecard (WoE/IV feature selection, Statsmodels econometric report)
   - **LightGBM** (30 Optuna trials)
   - **XGBoost** (30 Optuna trials)
3. **Evaluation:** AUC, Gini, KS, Brier score — computed overall and separately for thin-file vs bureau-history borrowers.
4. **Explainability:** SHAP (TreeExplainer) summary, dependence plots, individual waterfall plots; comparison with logistic regression coefficients.
5. **Fairness (Fairlearn):** Demographic parity difference (DPD), equalized odds difference (EOD) across gender, age group, and thin-file status; ThresholdOptimizer mitigation.

## Results

### Model Performance (Test Set, n = 46,127)

| Model | Group | AUC | Gini | KS | Brier |
|-------|-------|-----|------|----|-------|
| Logistic Regression | Overall | 0.7540 | 0.5080 | 0.3880 | 0.0682 |
| Logistic Regression | Thin-file | 0.7286 | 0.4571 | 0.3412 | 0.0839 |
| Logistic Regression | Bureau-history | 0.7571 | 0.5142 | 0.3938 | 0.0656 |
| **LightGBM** | **Overall** | **0.7712** | **0.5424** | **0.4089** | 0.1867 |
| LightGBM | Thin-file | 0.7542 | 0.5084 | 0.3900 | 0.2322 |
| LightGBM | Bureau-history | 0.7729 | 0.5457 | 0.4097 | 0.1792 |
| XGBoost | Overall | 0.7703 | 0.5406 | 0.4063 | 0.1844 |
| XGBoost | Thin-file | 0.7519 | 0.5037 | 0.3905 | 0.2300 |
| XGBoost | Bureau-history | 0.7723 | 0.5447 | 0.4084 | 0.1769 |

> After isotonic calibration: LightGBM Brier drops from 0.1867 to **0.0669**, XGBoost from 0.1844 to **0.0671**.

### Fairness Metrics (at ~80% acceptance rate)

| Model | DPD (Thin-file) | EOD (Thin-file) | Acceptance (Bureau) | Acceptance (Thin-file) |
|-------|-----------------|-----------------|--------------------|-----------------------|
| Logistic | 0.0684 | 0.0625 | 80.9% | 74.1% |
| LightGBM | 0.1006 | 0.0921 | 81.4% | 71.3% |
| XGBoost | 0.0990 | 0.1008 | 81.4% | 71.5% |

### ThresholdOptimizer Mitigation (LightGBM)

| Metric | Before | After |
|--------|--------|-------|
| DPD (thin-file) | 0.1006 | **0.0015** |
| EOD (thin-file) | 0.0921 | **0.0291** |
| Accuracy | — | 0.7127 |
| Balanced accuracy | — | 0.7003 |

### Summary: Performance × Interpretability × Fairness

| Model | AUC | Interpretability | DPD (thin-file) |
|-------|-----|-----------------|-----------------|
| Logistic Regression | 0.754 | High (coefficients, WoE) | 0.068 |
| LightGBM | **0.771** | Low (requires SHAP) | 0.101 |
| XGBoost | 0.770 | Low (requires SHAP) | 0.099 |

## Key Figures

| Figure | Description |
|--------|-------------|
| ![ROC](reports/figures/roc_curves.png) | ROC curves (test set) |
| ![Calibration](reports/figures/calibration_curves_with_isotonic.png) | Calibration before/after isotonic |
| ![SHAP Summary](reports/figures/shap_summary.png) | SHAP global feature importance |
| ![SHAP Dependence](reports/figures/shap_dependence_top5.png) | SHAP dependence plots (top 5) |
| ![AUC by Group](reports/figures/auc_by_group.png) | AUC by model and borrower group |
| ![Fairness](reports/figures/fairness_acceptance_rates.png) | Acceptance rates by sensitive attribute |
| ![Mitigation](reports/figures/threshold_optimizer_mitigation.png) | ThresholdOptimizer before/after |

## Key Findings

1. **Gradient boosting outperforms logistic regression** by +1.7 AUC points overall (0.771 vs 0.754), with a larger gap on thin-file borrowers (+2.6 points).
2. **Thin-file borrowers suffer a systematic performance gap** across all models: AUC drops 1.9–2.5 points vs bureau-history borrowers, and false rejection rates are 6–9 percentage points higher.
3. **The logistic scorecard is more equitable by default** (DPD = 0.068 vs 0.101 for LightGBM), though less discriminating.
4. **ThresholdOptimizer nearly eliminates thin-file disparity** (DPD: 0.101 → 0.002) at a moderate cost in balanced accuracy (0.700).
5. **Calibration is essential** for tree models: isotonic calibration reduces Brier score from 0.187 to 0.067 for LightGBM without affecting AUC.

## Limitations

- **Consumer credit, not SME data.** The Home Credit dataset contains individual consumer loans, not actual SME lending in Morocco. Thin-file status (no bureau history) is a *proxy* for underserved borrowers, not a perfect match for Moroccan SMEs.
- **No causal inference.** This is a predictive modelling exercise. We identify correlations between features and default, not causal mechanisms.
- **Static proxy for sensitive attribute.** Thin-file status is defined at application time and does not capture dynamic changes in bureau reporting.
- **External scores as black boxes.** `EXT_SOURCE_1/2/3` are the most predictive features but their construction is unknown, limiting economic interpretability.
- **Single dataset.** Results may not generalize to other credit markets, time periods, or lending contexts.

## Relevance to SME Lending in Morocco

Morocco's SME financing gap reflects a core information asymmetry: Bank Al-Maghrib reports that over 60% of SMEs lack the financial documentation required by traditional credit scoring. Our thin-file results show that ML models can partially compensate — LightGBM achieves AUC = 0.754 on borrowers with no bureau history, using alternative data (payment behaviour, application history). However, the same models create a 10-percentage-point acceptance gap, disproportionately rejecting thin-file applicants who are in fact creditworthy (false rejection rate: 24.9% vs 15.7%). Post-processing fairness methods (ThresholdOptimizer) can close this gap, but regulators and lenders must be explicit about the accuracy trade-off. For Bank Al-Maghrib's evolving AI governance framework, these results argue that (1) alternative data improves inclusion, (2) model explainability (SHAP) is necessary for supervisory review, and (3) fairness auditing should be mandatory before deployment.

## Reproduce

```bash
# 1. Clone
git clone https://github.com/1uxor/credit-scoring-fairness.git
cd credit-scoring-fairness

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download data from Kaggle
#    Place application_train.csv, bureau.csv, previous_application.csv,
#    installments_payments.csv in data/raw/

# 4. Run the full pipeline
make all
# Or step by step:
make data      # Load and merge data
make train     # Train models (Logistic, LightGBM, XGBoost)
make evaluate  # Evaluate + fairness analysis
make report    # Execute all notebooks
```

## Tools

Python 3.12, Pandas, Scikit-learn, XGBoost, LightGBM, SHAP, Fairlearn, Statsmodels, Optuna, Matplotlib, Seaborn.

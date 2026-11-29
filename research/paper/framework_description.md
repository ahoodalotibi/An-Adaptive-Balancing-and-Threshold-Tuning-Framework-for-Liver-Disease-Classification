# Proposed Framework Description: 5C-HFS + ABTT for Liver Disease Classification

## Project Title

**Liver Disease Classification System Using Five-Criteria Hybrid Feature Selection and Adaptive Balancing and Threshold Tuning**

## Short Description

This project proposes a machine learning-based liver disease classification framework designed for early screening support. The framework integrates **Five-Criteria Hybrid Feature Selection (5C-HFS)** with **Adaptive Balancing and Threshold Tuning (ABTT)** to improve recall-oriented prediction while controlling feature redundancy, required laboratory inputs, and class imbalance effects.

The final system uses a **CatBoost classifier** trained on selected clinically meaningful features and provides patient-level explanation using **SHAP**.

---

## Main Objective

The main objective is to develop an interpretable and screening-oriented liver disease classification pipeline that:

- Reduces missed liver disease cases by prioritizing recall.
- Handles imbalanced clinical data adaptively.
- Selects a compact set of clinically meaningful features.
- Reduces unnecessary laboratory input burden.
- Provides transparent patient-level explanations.
- Supports deployment through a simple clinical screening interface.

---

## Dataset

### Primary Dataset: ILPD

The **Indian Liver Patient Dataset (ILPD)** is widely used for liver disease prediction and includes demographic and biochemical laboratory features. It presents several practical challenges:

- Class imbalance.
- Overlapping class boundaries.
- Skewed laboratory biomarkers.
- Outliers.
- Redundant biochemical variables.
- Limited sample size.

### Additional Validation Dataset: LDPD

The **Liver Disease Patient Dataset (LDPD)** was used as an additional validation dataset to assess the generalizability and adaptive behavior of ABTT across a larger dataset.

---

## Proposed Framework Overview

The proposed framework consists of the following stages:

1. Data preparation and preprocessing.
2. Clinical feature engineering.
3. Five-Criteria Hybrid Feature Selection (5C-HFS).
4. Adaptive Balancing and Threshold Tuning (ABTT).
5. Multi-model development and comparison.
6. Final CatBoost model selection.
7. SHAP-based explainability.
8. Interface prototype for liver disease classification.

---

## Input Requirements

The deployed interface requires only the original clinical inputs needed to compute the final selected features.

| Input | Unit | Purpose |
|---|---:|---|
| Age | years | Used directly as a selected feature |
| Total Bilirubin | mg/dL | Used to compute Bilirubin_Ratio |
| Direct Bilirubin | mg/dL | Used to compute Bilirubin_Ratio |
| Alkaline Phosphatase | U/L | Used directly as a selected feature |
| ALT / SGPT | U/L | Used directly and in Liver_Stress_Score |
| AST / SGOT | U/L | Used in Liver_Stress_Score |
| Albumin | g/dL | Used in Liver_Stress_Score |

---

## Feature Engineering

### Bilirubin Ratio

```text
Bilirubin_Ratio = Direct_Bilirubin / (Total_Bilirubin + EPS)
```

### Liver Stress Score

```text
Liver_Stress_Score = (AST + ALT) / (Albumin + EPS)
```

where `EPS` is a small constant used to avoid division by zero.

---

## Final Selected Features

The final CatBoost model uses:

1. **Liver_Stress_Score**
2. **Alkaline_Phosphotase**
3. **ALT**
4. **Age**
5. **Bilirubin_Ratio**

> Note: `Alkaline_Phosphotase` follows the original column name used in the code artifacts.

---

## Five-Criteria Hybrid Feature Selection (5C-HFS)

5C-HFS selects compact and clinically meaningful features while avoiding unstable, redundant, or clinically costly inputs.

### Why Hybrid?

5C-HFS combines:

- **Filter-based selection:** statistical separation and redundancy analysis.
- **Embedded selection:** model-derived feature importance.
- **Wrapper-based selection:** greedy subset evaluation using cross-validation.

### Five Criteria

| Criterion | Meaning |
|---|---|
| Predictive Relevance | Measures how useful the feature is for classification |
| Class Separation | Measures how differently the feature behaves between liver and non-liver cases |
| Bootstrap Stability | Measures whether the feature remains informative across resampled subsets |
| Redundancy | Penalizes repeated or overlapping information |
| Required Tests | Penalizes features that require more original laboratory inputs |

### Feature-Level Score

```text
Score(f) = 0.35 PR(f) + 0.25 CS(f) + 0.20 BS(f) - 0.12 R(f) - 0.03 RT(f)
```

where:

- `PR(f)` = Predictive Relevance
- `CS(f)` = Class Separation
- `BS(f)` = Bootstrap Stability
- `R(f)` = Redundancy
- `RT(f)` = Required Tests

### Redundancy

Redundancy is treated as a soft penalty rather than a direct deletion rule. It considers:

- Linear redundancy using Spearman correlation.
- Nonlinear redundancy using mutual information.

### Required Tests

```text
RT(f) = |RequiredTests(f)|
```

At subset level:

```text
RT(S) = | union of RequiredTests(f) for all f in S |
```

This distinguishes between the number of selected model features and the number of original clinical tests required in practice.

### Subset Selection

After feature-level scoring:

1. Candidate features are ranked.
2. The top candidate pool is passed to greedy subset selection.
3. Candidate subsets of 4–6 features are evaluated.
4. Subsets are assessed using a screening-oriented utility function.
5. The final subset is selected based on recall, balanced performance, redundancy, and required tests.

---

## Adaptive Balancing and Threshold Tuning (ABTT)

ABTT jointly selects:

1. The most suitable class balancing method.
2. The most suitable operating threshold.

This is important because class balancing affects probability estimates, while threshold tuning determines how probabilities are converted into class labels.

### Candidate Balancing Methods

| Method | Purpose |
|---|---|
| None | Tests whether resampling is unnecessary |
| SMOTE | Generates synthetic minority samples |
| ADASYN | Focuses on difficult minority samples |
| Borderline-SMOTE | Generates synthetic samples near class boundaries |
| SMOTETomek | Combines SMOTE with Tomek-link cleaning |
| SMOTEENN | Combines SMOTE with Edited Nearest Neighbor cleaning |

### Internal Evaluation

ABTT uses an internally tuned Random Forest evaluator with:

- Optuna hyperparameter tuning.
- 25 tuning trials.
- 10-fold stratified cross-validation.

The Random Forest is not the final classifier; it is used as a consistent internal evaluator for balancing strategy comparison.

### Threshold Tuning

ABTT searches thresholds from:

```text
0.05 to 0.90
```

under clinical constraints:

```text
Recall >= target
Specificity >= 0.40
```

Recall targets are relaxed gradually:

```text
0.90 -> 0.88 -> 0.85 -> 0.83 -> 0.80
```

### Clinical Score

```text
ClinicalScore = 0.35 Recall + 0.30 MCC + 0.20 GMean + 0.15 Specificity
```

### ABTT Score

```text
ABTT(b) = MeanClinicalScore(b) - 0.05 * STDClinicalScore(b)
```

This rewards strong screening performance while penalizing unstable balancing strategies.

### Final Selected Balancing Method

For ILPD, ABTT selected:

```text
SMOTE
```

---

## Model Development

The selected features and ABTT-selected balancing method are used to train and compare:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost
- Hard Voting
- Stacking
- Bagging

The final model is selected using recall, specificity, MCC, GMean, F1-score, ROC-AUC, PR-AUC, and false-negative count.

---

## Final Model

```text
CatBoost + SMOTE + tuned threshold
```

Final operating threshold:

```text
Threshold = 0.30
```

---

## Final ILPD Performance

| Metric | Value |
|---|---:|
| Accuracy | 79.5% |
| Recall | 91.6% |
| Specificity | 50.0% |
| F1-score | 86.4% |
| MCC | 0.467 |
| ROC-AUC | 0.786 |
| PR-AUC | 0.881 |

---

## Explainability

The framework uses SHAP to provide patient-level feature explanations.

The explanation focuses on:

- Liver_Stress_Score
- Age
- Bilirubin_Ratio
- Alkaline_Phosphotase
- ALT

A positive SHAP value increases predicted liver-risk probability, while a negative SHAP value decreases it.

---

## Interface Prototype

The interface is a screening-support prototype.

### Interface Inputs

- Age
- Total Bilirubin
- Direct Bilirubin
- Alkaline Phosphatase
- ALT
- AST
- Albumin

### Interface Outputs

- Predicted class
- Liver-risk probability
- Decision threshold
- SHAP explanation
- Feature contribution table

### Clinical Use Note

The interface is a proof-of-concept screening-support tool and does not replace physician diagnosis or clinical judgment.

---

## LDPD Validation and Generalization

LDPD was used to evaluate whether ABTT generalizes beyond ILPD. The results supported the main design assumption: the best balancing method may vary across datasets. Therefore, adaptive balancing and threshold tuning are preferable to fixing one balancing strategy for all datasets.

---

## Main Contributions

1. A recall-oriented liver disease classification framework.
2. A Five-Criteria Hybrid Feature Selection method.
3. An adaptive balancing and threshold tuning strategy.
4. A compact feature representation based on clinically meaningful inputs.
5. A CatBoost-based final model with patient-level SHAP explanations.
6. An interface prototype aligned with the final selected feature space.
7. Additional validation using LDPD to support generalization.

---

## Limitations

- Evaluated primarily on public datasets.
- Interface has not been clinically validated.
- External multi-center validation is still required.
- The tuned threshold is screening-oriented and should not be used as a diagnostic cutoff without clinical validation.
- Required tests and engineered features should be reviewed by clinical experts before deployment.

---

## Future Work

Future work should focus on:

- Testing 5C-HFS on different medical datasets.
- Applying ABTT to additional imbalanced clinical datasets.
- Optimizing ABTT runtime for faster deployment.
- Evaluating the framework on external multi-center clinical data.
- Improving calibration of predicted risk probabilities.
- Developing a clinical-grade interface.
- Conducting usability testing with healthcare professionals.
- Validating the framework prospectively in real clinical screening workflows.

---

## Keywords

liver disease detection; early detection; ILPD; LDPD; 5C-HFS; ABTT; hybrid feature selection; imbalanced data; threshold tuning; CatBoost.

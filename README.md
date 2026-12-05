# Human-Factor Cyber Risk — Predicting Who Clicks Under Pressure

Can you predict which employees will click a phishing link under pressure — before any phishing test is run? This project answers that question with a survey of **1,247 participants across 12 organisations**, each measured on phishing click rates under three pressure conditions, plus security awareness and behaviour scores.

## What this project does

The target is binary: a participant is **high-risk** when their high-pressure click rate is 0.5 or above (761 of 1,247 participants, 61.03%). The models predict that label from background and survey features only — age group, gender, role, technical background, security training history, months since training, and awareness and behaviour scores. The three click-rate columns are deliberately excluded from the features, because the target is built from the high-pressure click rate.

## Results (held-out test set, n = 250)

| Model | Train accuracy | CV accuracy (5-fold) | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **RandomForest** | 1.0000 | 0.9548 | **0.964** | 0.9675 | 0.9739 | 0.9707 | 0.9942 |
| LogisticRegression | 0.9609 | 0.9568 | 0.948 | 0.9430 | 0.9739 | 0.9582 | 0.9947 |
| Dummy (always high-risk) | — | — | 0.612 | — | — | 0.3797 (macro) | — |

Best model: **RandomForest — test accuracy 0.964**, precision 0.9675, recall 0.9739, F1 0.9707, ROC-AUC 0.9942, 5-fold CV accuracy 0.9548. A majority-class baseline scores only 0.612, so the gain is real.

**An honest limit, stated in the notebook:** the target is nearly separated by one binary feature — 94.02% of participants without a technical background are high-risk, against 1.35% of participants with one — and technical background carries 0.6621 of the RandomForest feature importance. The 0.964 accuracy measures how cleanly this survey separates, not a general rule for predicting phishing risk in other populations. Training receipt alone barely separates risk (0.5974 with training vs 0.6478 without), and the RandomForest train accuracy of 1.0 against a test accuracy of 0.964 (gap +0.036) shows the forest memorises the training set without hurting held-out performance (CV 0.9548, test 0.964).

Final live check on the first 3 held-out test participants: **2/3 correct** (row 1 high-risk correct, row 2 low-risk correct, row 3 predicted high-risk but truly low-risk).

## Key findings

- **Pressure reveals risk.** Mean click rates rise with pressure: 0.194 (normal) → 0.291 (mild) → 0.563 (high).
- **Training alone is a weak signal.** Receiving security training moves the high-risk rate from 0.6478 to only 0.5974, and months since training shows no steady decay.
- **Awareness scores overlap.** Low-risk participants average 8.36 on awareness vs 6.67 for high-risk; behaviour 6.41 vs 5.70 — useful, but no clean line.
- **Background dominates.** Technical background (importance 0.6621), awareness score (0.1401) and behaviour score (0.0758) drive the model; every other feature is below 0.04.

## Graphs

![Distribution of the derived risk score](figures/01_risk_score_distribution.png)

![Security awareness score by high-risk label](figures/02_awareness_score_by_risk.png)

![Security behaviour score by high-risk label](figures/03_behaviour_score_by_risk.png)

![Correlation between the three click-rate columns](figures/04_click_rate_correlation_heatmap.png)

![Awareness vs behaviour score, coloured by high-risk label](figures/05_awareness_vs_behaviour_scatter.png)

![Confusion matrices for both models](figures/06_confusion_matrices.png)

![ROC curves on the held-out test set](figures/07_roc_curves.png)

![RandomForest feature importance (top 10)](figures/08_feature_importance.png)

![Learning curve — RandomForest](figures/09_learning_curve.png)

## Contents

- `54-human-factor-cyber-risk-github.ipynb` — the full analysis notebook (33 code cells, 0 markdown cells, executed end to end with stored outputs, no errors)
- `REPORT.md` — the full 12-section report: abstract, gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, reproducibility
- `figures/` — all 9 plots from the notebook
- `participant_data.csv` — the dataset (1,247 participants, 12 organisations); place it in the same folder as the notebook

## Reproducibility

Run the notebook top to bottom with `participant_data.csv` in the same folder. Fixed seeds: split `random_state=42` (stratified 80/20: 997 train, 250 test), 5-fold CV shuffled with `random_state=42`, RandomForest 300 trees with `random_state=42`. Expected: RandomForest test accuracy 0.964, CV 0.9548, F1 0.9707, ROC-AUC 0.9942; final demo 2/3 correct.

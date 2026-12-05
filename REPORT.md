# Human-Factor Cyber Risk: Predicting Who Clicks Under Pressure

## 1. Title

**Human-Factor Cyber Risk — Predicting High-Risk Phishing Behaviour from Participant Data**

A machine-learning analysis of 1,247 survey participants across 12 organisations, predicting which participants are high-risk clickers under high-pressure phishing conditions from their background, training history, and security awareness and behaviour scores.

## 2. Abstract

Phishing succeeds through people, not only through technology. This project asks whether a participant's risk of clicking a phishing link under pressure can be predicted before any phishing test is run, using only background and survey features — age group, gender, role, technical background, security training history, months since training, and security awareness and behaviour scores.

The data cover 1,247 participants in 12 organisations, each with measured click rates under three pressure conditions (normal, mild pressure, high pressure). The target is binary: `high_risk = 1` when a participant's high-pressure click rate is 0.5 or above. 761 participants (61.03%) are high-risk and 486 (38.97%) are low-risk.

Two models were trained on an 80/20 stratified split (997 train, 250 test) with a scikit-learn pipeline (median imputation and standard scaling for numeric features; most-frequent imputation and one-hot encoding for categorical features): a RandomForest (300 trees) and a Logistic Regression (C = 1.0). The RandomForest is the best model by test accuracy: **0.964 test accuracy, 0.9675 precision, 0.9739 recall, 0.9707 F1, 0.9942 ROC-AUC**, with 5-fold cross-validation accuracy of 0.9548. Logistic Regression is close behind at 0.948 test accuracy with the highest ROC-AUC, 0.9947.

The headline result comes with an honest limit, stated in the notebook itself: the target is nearly separated by a single binary feature, technical background (94.02% of non-technical participants are high-risk versus 1.35% of technical participants), which carries 0.6621 of the RandomForest feature importance. The 0.964 accuracy therefore measures how cleanly this survey separates, not a general rule for predicting phishing risk in other populations. A final live check on the first 3 held-out test participants gives 2/3 correct.

## 3. Gap

Security awareness training is the standard defence against phishing, but the numbers in this data show that training alone barely separates risky from safe participants:

- Participants who received security training have a high-risk rate of **0.5974** (929 participants), against **0.6478** for those who did not (318 participants) — a difference of only 0.05.
- Time since training does not decay risk steadily either: the high-risk rate is 0.4182 for participants trained 0 months ago, then jumps to 0.6161 (0–3 months), 0.5673 (3–6 months), 0.6062 (6–12 months) and 0.6181 (over 12 months). Risk does not fall as training gets fresher in any clean pattern.
- Security awareness scores overlap heavily between the two groups: low-risk participants average 8.36 (std 1.58) and high-risk participants average 6.67 (std 1.77) on a 0–10 scale. Behaviour scores overlap even more: 6.41 versus 5.70. No single score draws a clean line.

What does separate the groups is the combination of background and scores, and above all technical background: **94.02% of participants without a technical background are high-risk, against 1.35% of participants with one** (755 of 803 versus 6 of 444). The gap this project addresses is therefore a practical one: single-factor signals — training received, months since training, or an awareness score on its own — are weak predictors of who will click under pressure, while the combined human-factor profile is strongly predictive. Organisations that screen on training completion or awareness score alone are screening on the weakest signals in the data.

A second, related gap is pressure itself. Mean click rates rise sharply with pressure: 0.194 under normal conditions, 0.291 under mild pressure, and 0.563 under high pressure. Risk that is invisible in calm conditions appears under pressure, so a risk model must predict the high-pressure outcome, not the calm-condition one.

## 4. Innovation

Three choices make this analysis different from a plain click-rate summary:

1. **Predict the high-pressure outcome from non-click features only.** The three click-rate columns are deliberately excluded from the model features, because the target is built from the high-pressure click rate. Using them would leak the answer. The model predicts risk from age group, gender, role, technical background, training history, months since training, and awareness and behaviour scores — information an organisation holds before any phishing simulation runs.
2. **A pressure-weighted risk score.** A derived `risk_score` combines the three conditions with weights 0.5 (high pressure), 0.3 (mild pressure) and 0.2 (normal), scaled to 0–100, with bands Low (below 40), Medium (40–60) and High (above 60). The bands give 550 Low, 571 Medium and 126 High participants, a simple triage view that sits alongside the binary model.
3. **A measured, leakage-free baseline and a stated limit.** A majority-class dummy baseline (always predict high-risk) scores 0.612 test accuracy and 0.3797 macro F1, so the models' 0.948–0.964 is a real gain, not a majority-class artefact. At the same time the report states plainly that the accuracy is driven by one near-separating feature and should not be read as a general rule for other populations — the notebook's own quality-gate cell says exactly this.

## 5. Methodology

The notebook has 33 code cells, 0 markdown cells and 0 comments, and runs end to end with no errors. The pipeline is:

1. **Load.** `participant_data.csv` is read from the same folder (1,247 rows, 13 columns).
2. **Derive the target and risk score.** `risk_score = 100 * (0.5 * high_pressure_click_rate + 0.3 * mild_pressure_click_rate + 0.2 * normal_condition_click_rate)`; `risk_band` is Low / Medium / High at cut points 40 and 60; `high_risk = 1` when `high_pressure_click_rate >= 0.5`.
3. **Explore.** Shape, dtypes, descriptive statistics, missing values, duplicates, target distribution, risk-score distribution, group means by target, high-risk rates by technical background, age group, gender, role, training received, months since training and organisation, click-rate correlations, and plots (risk-score histogram, awareness and behaviour boxplots by target, correlation heatmap, awareness-versus-behaviour scatter).
4. **Clean and validate ranges.** 318 missing values in `months_since_training` (all belong to participants who never received training); 0 exact duplicate rows; 0 click-rate values outside [0, 1]; 0 awareness or behaviour scores outside [0, 10]. No rows are removed — the only missing column is handled by median imputation inside the modelling pipeline.
5. **Split.** Stratified 80/20 split, `random_state=42`: 997 train, 250 test. Train high-risk share 0.6098; test high-risk share 0.612 (153 of 250).
6. **Preprocess inside a pipeline.** Numeric features: median imputation, then standard scaling. Categorical features (age_group, gender, role): most-frequent imputation, then one-hot encoding. The preprocessor is fitted on training data only, inside each model pipeline, so no test information leaks into training.
7. **Baseline.** A `DummyClassifier` predicting the majority class (always high-risk).
8. **Models.** RandomForestClassifier (300 trees, `random_state=42`) and LogisticRegression (C = 1.0, `max_iter=1000`), each wrapped in the same preprocessing pipeline.
9. **Cross-validation.** 5-fold stratified cross-validation on the training set only (`StratifiedKFold`, 5 splits, shuffled, `random_state=42`), accuracy per fold.
10. **Evaluate.** Test accuracy, precision, recall, F1 and ROC-AUC for both models; classification report, confusion matrices and ROC curves for the best model; RandomForest feature importance; Logistic Regression coefficients; a learning curve (F1 macro, 3-fold) for the best model.
11. **Quality gate.** Train accuracy, CV accuracy, test accuracy, train–test gap and a verdict, printed in the notebook.
12. **Final prediction demo.** The best model predicts the first 3 held-out test participants in order, with the true label shown next to each prediction.

Tools: Python, pandas, NumPy, matplotlib, seaborn, scikit-learn.

## 6. Dataset

| Item | Detail |
|---|---|
| File | `participant_data.csv` (shipped in the same folder as the notebook) |
| Rows | 1,247 participants |
| Columns | 13 original + 3 derived (`risk_score`, `risk_band`, `high_risk`) = 16 |
| Organisations | 12 (ORG1–ORG12; largest ORG1 with 125 participants, smallest ORG2 and ORG11 with 85 each) |
| Target | `high_risk`: 1 when `high_pressure_click_rate >= 0.5`; 761 high-risk (61.03%), 486 low-risk (38.97%) |
| Features used (8) | `age_group`, `gender`, `role`, `technical_background`, `received_security_training`, `months_since_training`, `security_awareness_score`, `security_behavior_score` |
| Features excluded | `participant_id`, `organization`, and the three click-rate columns (excluded to avoid leakage — the target is built from the high-pressure click rate) |
| Missing values | `months_since_training`: 318 missing, all for participants who never received training; every other column: 0 |
| Duplicates | 0 exact duplicate rows |
| Range checks | 0 click-rate values outside [0, 1]; 0 awareness/behaviour scores outside [0, 10] |
| Split | Stratified 80/20, `random_state=42`: 997 train, 250 test |

Descriptive statistics (numeric columns, 1,247 rows):

| Column | Mean | Std | Min | 25% | Median | 75% | Max |
|---|---|---|---|---|---|---|---|
| months_since_training (n = 929) | 11.509 | 7.012 | 0.000 | 5.000 | 12.000 | 17.000 | 23.000 |
| security_awareness_score | 7.329 | 1.886 | 1.000 | 6.016 | 7.384 | 8.888 | 10.000 |
| security_behavior_score | 5.981 | 1.685 | 1.000 | 4.785 | 6.050 | 7.322 | 9.979 |
| normal_condition_click_rate | 0.194 | 0.074 | 0.064 | 0.119 | 0.203 | 0.252 | 0.406 |
| mild_pressure_click_rate | 0.291 | 0.112 | 0.096 | 0.179 | 0.305 | 0.378 | 0.609 |
| high_pressure_click_rate | 0.563 | 0.214 | 0.186 | 0.346 | 0.590 | 0.730 | 0.990 |
| risk_score | 40.769 | 15.556 | 13.494 | 25.026 | 42.700 | 52.879 | 75.868 |

High-risk rate by group (from the exploratory cells):

| Group | High-risk rate | Count |
|---|---|---|
| No technical background | 0.9402 | 803 |
| Technical background | 0.0135 | 444 |
| Age 55+ | 0.7265 | 117 |
| Age 18–24 | 0.6318 | 201 |
| Age 25–34 | 0.5949 | 353 |
| Age 35–44 | 0.5895 | 324 |
| Age 45–54 | 0.5873 | 252 |
| Female | 0.6328 | 580 |
| Male | 0.5793 | 599 |
| Non-binary | 0.7000 | 60 |
| Management role | 0.6556 | 270 |
| Technical role | 0.6230 | 313 |
| No security training received | 0.6478 | 318 |
| Security training received | 0.5974 | 929 |
| ORG4 (highest) | 0.704 | 98 |
| ORG12 (lowest) | 0.491 | 116 |

The three click-rate columns are almost perfectly correlated with each other (0.999–1.000) and with the derived risk score (1.000), because the click rates rise together with pressure and the risk score is a weighted sum of them. Awareness and behaviour scores are lower for high-risk participants (awareness 6.67 vs 8.36; behaviour 5.70 vs 6.41), but the distributions overlap.

## 7. Results

### 7.1 Model comparison (held-out test set, n = 250)

| Model | Train accuracy | CV accuracy (5-fold) | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **RandomForest** | **1.0000** | 0.9548 | **0.964** | **0.9675** | 0.9739 | **0.9707** | 0.9942 |
| LogisticRegression | 0.9609 | 0.9568 | 0.948 | 0.9430 | 0.9739 | 0.9582 | 0.9947 |
| Dummy (always high-risk) | — | — | 0.612 | — | — | 0.3797 (macro) | — |

Best model by test accuracy: **RandomForest — test accuracy 0.964**. Logistic Regression has the slightly higher ROC-AUC (0.9947 vs 0.9942) and the slightly higher 5-fold CV accuracy (0.9568 vs 0.9548), so the two models are close; RandomForest wins on the test set by 0.016.

Cross-validation folds (accuracy per fold, training set only):

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean | Std |
|---|---|---|---|---|---|---|---|
| RandomForest | 0.9600 | 0.9650 | 0.9749 | 0.9447 | 0.9296 | 0.9548 | 0.0159 |
| LogisticRegression | 0.9700 | 0.9700 | 0.9598 | 0.9497 | 0.9347 | 0.9568 | 0.0134 |

### 7.2 Classification report — RandomForest (best model, test set, n = 250)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| low-risk | 0.9583 | 0.9485 | 0.9534 | 97 |
| high-risk | 0.9675 | 0.9739 | 0.9707 | 153 |
| accuracy | | | 0.9640 | 250 |
| macro avg | 0.9629 | 0.9612 | 0.9620 | 250 |
| weighted avg | 0.9640 | 0.9640 | 0.9640 | 250 |

### 7.3 Confusion matrices (test set, n = 250)

| | RandomForest | | LogisticRegression | |
|---|---|---|---|---|
| Actual \ Predicted | low-risk | high-risk | low-risk | high-risk |
| low-risk | **92** | 5 | **88** | 9 |
| high-risk | 4 | **149** | 4 | **149** |

RandomForest: 241 of 250 correct (0.964). Logistic Regression: 237 of 250 correct (0.948). Both models miss the same 4 high-risk participants (false negatives); RandomForest makes fewer false alarms (5 vs 9).

![Confusion matrices for both models](figures/06_confusion_matrices.png)

![ROC curves on the held-out test set](figures/07_roc_curves.png)

### 7.4 Exploratory graphs

![Distribution of the derived risk score](figures/01_risk_score_distribution.png)

![Security awareness score by high-risk label](figures/02_awareness_score_by_risk.png)

![Security behaviour score by high-risk label](figures/03_behaviour_score_by_risk.png)

![Correlation between the three click-rate columns](figures/04_click_rate_correlation_heatmap.png)

![Awareness vs behaviour score, coloured by high-risk label](figures/05_awareness_vs_behaviour_scatter.png)

### 7.5 What drives the prediction

RandomForest feature importance (top 10 of 19 encoded features):

| Feature | Importance |
|---|---|
| technical_background | 0.6621 |
| security_awareness_score | 0.1401 |
| security_behavior_score | 0.0758 |
| months_since_training | 0.0388 |
| age_group_35-44 | 0.0124 |
| role_Professional | 0.0074 |
| age_group_55+ | 0.0069 |
| gender_Male | 0.0065 |
| gender_Female | 0.0064 |
| age_group_25-34 | 0.0063 |

![RandomForest feature importance (top 10)](figures/08_feature_importance.png)

Technical background alone carries 0.6621 of the importance — two-thirds of the model's signal. Awareness (0.1401) and behaviour (0.0758) scores are the next strongest. Every other feature is below 0.04, and `received_security_training` is only 0.0054: whether someone was trained matters far less than their background and scores.

Logistic Regression coefficients (scaled features, by absolute value, top 5): technical_background −4.466, security_awareness_score −2.100, age_group_35-44 −1.628, age_group_18-24 +1.106, role_Professional −0.710. The signs agree with the forest: a technical background and a higher awareness score push the prediction toward low-risk.

## 8. Validation

### 8.1 Cross-validation

5-fold stratified cross-validation on the training set only (997 rows):

- RandomForest: mean 0.9548, std 0.0159, folds [0.9600, 0.9650, 0.9749, 0.9447, 0.9296].
- LogisticRegression: mean 0.9568, std 0.0134, folds [0.9700, 0.9700, 0.9598, 0.9497, 0.9347].

CV and test accuracy agree closely: RandomForest CV 0.9548 vs test 0.964 (difference 0.0092); Logistic Regression CV 0.9568 vs test 0.948 (difference 0.0088). The models generalise within this survey population.

### 8.2 Train / test gap and overfit check

| Check | RandomForest (best model) |
|---|---|
| Train accuracy | 1.0000 |
| CV accuracy (5-fold, train only) | 0.9548 |
| Test accuracy (held out, n = 250) | 0.964 |
| Train–test gap | **+0.036** |
| \|CV − test\| | 0.0092 |
| Quality-gate verdict (notebook) | **ok** |

**Verdict: no harmful overfitting on the held-out data, with one honest caveat.** The train accuracy of 1.0 means the forest fully memorises the training set — expected for 300 unpruned trees — but the held-out test accuracy (0.964) and CV accuracy (0.9548) stay within 0.05 of each other and of the training score, so the memorisation does not hurt held-out performance here. The learning curve confirms the same picture: mean train F1 (macro) is 1.0 at every training size (66, 215, 365, 514, 664 participants), while mean validation F1 (macro) is flat at 0.9435, 0.9563, 0.9469, 0.9489 and 0.952 — validation performance does not fall as more training data is added, so the model is not overfitting in a way that damages generalisation within this data. It is also not underfitting: validation F1 is already 0.94+ at the smallest training size.

![Learning curve — RandomForest](figures/09_learning_curve.png)

The real limit is not overfitting but separability: the target is nearly separated by one binary feature (technical background), so the 0.964 test accuracy mostly measures how cleanly this survey separates. It should not be read as a general rule for predicting phishing risk in other populations. Logistic Regression, which cannot memorise the training set (train 0.9609), reaches nearly the same test accuracy (0.948), which supports the conclusion that the signal is in the data, not in the forest's capacity.

## 9. Final Prediction Demo + Verdict

The last notebook cell runs a live check: the best model (RandomForest, test accuracy 0.964) predicts the first 3 held-out test participants, taken in order, with the true label shown next to each prediction.

| Row | Predicted | True | Result |
|---|---|---|---|
| 1 | high-risk | high-risk | **CORRECT** |
| 2 | low-risk | low-risk | **CORRECT** |
| 3 | high-risk | low-risk | **WRONG** |
| **Total** | | | **2 / 3 correct** |

**Verdict:** the demo passes 2 of 3. Row 3 is a false alarm — the model flags a low-risk participant as high-risk. That is the safer direction of error for a screening tool (a false alarm costs a training invitation; a missed high-risk participant costs a click), and it matches the confusion matrix, where false positives (5) slightly outnumber false negatives (4). The demo is a 3-row sanity check, not a performance claim; the measured performance is the test set: 0.964 accuracy, 0.9739 recall, 0.9707 F1 over 250 held-out participants.

## 10. Future Plan

1. **Test on a new population.** The current result is measured on one survey of 1,247 participants. The next step is a fresh sample from different organisations to check whether the 0.964 accuracy holds or drops once technical background no longer separates the target so cleanly.
2. **Drop the near-separating feature and re-measure.** Re-train without `technical_background` to find the honest accuracy of the remaining features (awareness, behaviour, training history, demographics). That number is the one that would matter if background data were unavailable or unusable.
3. **Tune and regularise the forest.** Limit tree depth or set a minimum leaf size to bring train accuracy down from 1.0 and check whether test accuracy and CV stay at 0.9548–0.964.
4. **Calibrate probabilities.** The ROC-AUC is 0.9942, but the operating threshold is the default 0.5. Tune the threshold for a chosen false-alarm budget, since a screening tool cares more about recall on high-risk participants than about raw accuracy.
5. **Add behaviour over time.** Months since training shows a non-monotonic pattern (lowest risk at 0 months, then a jump). A follow-up survey with repeated measures per participant could separate training recency from training quality.
6. **Fairness check by group.** High-risk rates differ by age (55+ at 0.7265) and gender (Non-binary at 0.7000 on only 60 participants). Any deployment should report false-positive and false-negative rates per group before use.

## 11. References

- Participant survey data: `participant_data.csv` — 1,247 participants, 12 organisations, phishing click rates under three pressure conditions, with security awareness and behaviour scores. Shipped in the same folder as the notebook.
- scikit-learn user guide: RandomForestClassifier, LogisticRegression, StratifiedKFold cross-validation, learning curves, `ColumnTransformer` and `Pipeline` for leakage-free preprocessing.
- pandas documentation: data loading, grouping and descriptive statistics used in the exploratory cells.
- matplotlib and seaborn documentation: the histograms, boxplots, heatmap, scatter plot, confusion-matrix heatmaps, ROC curves, feature-importance chart and learning curve in this report.
- Notebook: `54-human-factor-cyber-risk-github.ipynb` in this repository (33 code cells, 0 markdown cells, executed end to end with stored outputs).

## 12. Reproducibility

1. Place `participant_data.csv` in the same folder as the notebook (it is already there).
2. Install the dependencies: Python 3, pandas, NumPy, matplotlib, seaborn, scikit-learn.
3. Open `54-human-factor-cyber-risk-github.ipynb` and run all cells top to bottom (Kernel → Restart & Run All). The notebook has 33 code cells, 0 markdown cells and 0 comments; every cell is already executed with stored outputs, and there are no error outputs.
4. Fixed seeds: train/test split `random_state=42`, stratified; 5-fold CV `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`; RandomForest `random_state=42`, 300 trees.
5. Expected outputs, exactly as stored in the notebook and in `results_summary.csv`:
   - Data shape (1247, 16) after derived columns; train (997, 8), test (250, 8).
   - RandomForest: train 1.0, CV 0.9548, test accuracy 0.964, precision 0.9675, recall 0.9739, F1 0.9707, ROC-AUC 0.9942.
   - LogisticRegression: train 0.9609, CV 0.9568, test accuracy 0.948, precision 0.943, recall 0.9739, F1 0.9582, ROC-AUC 0.9947.
   - Final prediction demo: 2/3 correct (rows 1 and 2 correct, row 3 wrong).
6. Figures in `figures/` are extracted from the notebook's stored image outputs; they regenerate identically on re-run.

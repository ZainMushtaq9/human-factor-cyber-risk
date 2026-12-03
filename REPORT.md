# Human-Factor Cyber Risk — Behaviour-Based Phishing-Click Risk Scoring
## Complete Report
**Notebook:** `human-factor-cyber-risk.ipynb` (40 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 3 December 2026
**Seed used everywhere:** 42
**What this notebook does:** it builds a behaviour-based cyber risk score for each of 1,247 survey participants from their phishing click rates under normal, mild-pressure and high-pressure conditions, groups participants into Low / Medium / High risk bands, and trains a classifier that predicts high-risk participants from demographics, role, technical background, training history and awareness/behaviour scores — without ever using the click-rate columns as features, because those columns are circular with the target (see §5 and §8).
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Participant survey on phishing behaviour — 1,247 participants across 12 organisations, with security awareness and behaviour scores and phishing click rates under three pressure conditions |
| Risk score | `risk_score = 100 * (0.5 * high-pressure click rate + 0.3 * mild-pressure click rate + 0.2 * normal-condition click rate)`; bands Low < 40, Medium 40–60, High > 60 |
| Model | Random forest (`RandomForestClassifier`, n_estimators=300) + logistic regression comparison, one-hot encoded categoricals |
| Target | `high_risk`: 1 = high-pressure click rate ≥ 0.5 (761 participants, 61.0%), 0 = below 0.5 (486 participants, 39.0%) |
| Features (8) | age group, gender, role, technical background, received security training, months since training (−1 when untrained), security awareness score, security behaviour score |
**What the code does (by cell number in the downloaded file):**
- **Cell 1:** imports, seed 42, output folders.
- **Cell 2:** loads the dataset file — `data/participant_data.csv` — and builds the risk score, risk band and target.
- **Cells 3–32:** EDA 1–30 (see §3).
- **Cell 33:** features/target, 80/20 stratified split (seed 42); click-rate columns excluded from the features.
- **Cell 34:** random forest + logistic regression training.
- **Cell 35:** test-set evaluation, model comparison table, confusion matrix, classification report.
- **Cell 36:** ROC curves.
- **Cell 37:** 5-fold cross-validation of the random forest on the training set.
- **Cell 38:** random forest feature importances.
- **Cell 39:** learning curve (F1 macro, 3-fold).
- **Cell 40:** run summary saved to `outputs/models/run_summary.txt`.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Participant survey on phishing behaviour and security awareness |
| Local copy in this repo | `data/participant_data.csv` (1,247 rows, 173 KB) |
| Rows | **1,247** |
| Columns | **13** — 12 survey columns + derived `risk_score`, `risk_band`, `high_risk` |
| Target | `high_risk`: 1 = high-pressure click rate ≥ 0.5 — **761 (61.03%)**; 0 = below 0.5 — **486 (38.97%)** |
| Risk bands | Low (<40): **550 (44.1%)**; Medium (40–60): **571 (45.8%)**; High (>60): **126 (10.1%)** |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **318 in `months_since_training` only** — exactly the 318 participants who never received security training; 0 missing in every other column |
| Train / test split | 80/20, seed 42, stratified → train **997**, test **250** (test: 97 low-risk, 153 high-risk) |
| Organisations | 12 (ORG1–ORG12); roles: Professional 424, Technical 313, Management 270, Administrative 167, Other 73 |
### Columns
participant_id, organization, age_group, gender, role, technical_background (yes/no), received_security_training (yes/no), months_since_training, security_awareness_score (0–10), security_behavior_score (0–10), normal_condition_click_rate, mild_pressure_click_rate, high_pressure_click_rate.
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). EDA cells work on the loaded data; the derived `risk_score`, `risk_band` and `high_risk` columns are built once in cell 2 and used throughout.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 1,247 rows × 13 columns (16 with derived columns) |
| 2 | First 10 rows | `head(10)` | Real survey rows; no obvious data-entry errors |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | Numeric summary | Awareness mean 7.33/10; behaviour mean 5.98/10; high-pressure click mean 0.56 |
| 5 | Target balance | Counts, % and bar chart | 761 high-risk (61.0%) vs 486 low-risk (39.0%) |
| 6 | Risk score distribution | Histogram + band counts | Mean risk score ~40.8; Low 550, Medium 571, High 126 |
| 7 | Missing values | Literal NaNs per column | 318 missing months-since-training = the 318 untrained participants |
| 8 | Duplicates and unique values | Duplicates, unique counts | 0 duplicates; 1,247 unique participant IDs |
| 9 | Age group distribution | Bar chart | 25–34 is the largest group (353); 55+ the smallest (117) |
| 10 | Gender distribution | Bar chart | Male 599, Female 580, Non-binary 60, Prefer not to say 8 |
| 11 | Role distribution | Bar chart | Professional 424, Technical 313, Management 270, Administrative 167, Other 73 |
| 12 | Technical background by target | Crosstab + bar chart | **Near-separation**: 755 of 803 non-technical participants are high-risk; only 6 of 444 technical participants are |
| 13 | Received training by target | Crosstab + bar chart | High-risk rate 64.9% untrained vs 59.7% trained — small difference |
| 14 | Months since training distribution | Histogram | Trained participants only; most trained within the last year |
| 15 | Awareness score distribution | Histogram | Mean 7.33/10, spread 0–10 |
| 16 | Behaviour score distribution | Histogram | Mean 5.98/10 |
| 17 | Normal-condition click rate | Histogram | Mean 0.19 |
| 18 | Mild-pressure click rate | Histogram | Mean 0.29 |
| 19 | High-pressure click rate | Histogram | Mean 0.56; threshold 0.5 marked |
| 20 | Correlation heatmap | Full correlation matrix | The three click rates correlate 0.999 with each other; awareness correlates −0.60 with high-pressure clicks |
| 21 | Awareness score by target | Group stats + boxplot | Low-risk mean 8.36 vs high-risk mean 6.67 |
| 22 | Behaviour score by target | Group stats + boxplot | Low-risk mean 6.41 vs high-risk mean 5.70 |
| 23 | High-risk rate by age group | Rate table + chart | 55+ highest at 72.7% (n=117); other groups 59–63% |
| 24 | High-risk rate by role | Rate table + chart | Management 65.6% highest; Other 56.2% lowest — small spread |
| 25 | High-risk rate by training and months since training | Rate table + chart | Untrained 64.9%; trained 55–62% with no clear decay by months since training |
| 26 | Risk score by role | Group stats + boxplot | Mean risk score ~39–42 for every role — role does not separate risk |
| 27 | Click rate by pressure level | Bar chart | Mean click rate rises with pressure: 0.19 normal → 0.29 mild → 0.56 high |
| 28 | Risk band by role | Stacked bar chart | Band mix is similar across roles |
| 29 | Risk score by technical background and training | Table + chart | Non-technical mean ~50–52 vs technical mean ~23–24; training moves the score by only ~2 points within each group |
| 30 | Correlation of each feature with target, ranked | Ranked table + bar chart | Risk score +0.87 (built from the click rates), awareness −0.44, behaviour −0.21, months since training +0.04 |
**Main EDA conclusions:** pressure is the dominant driver of clicking (mean click rate 0.19 → 0.29 → 0.56), and technical background nearly determines the target in this data (EDA 12, EDA 29). Awareness separates the groups (8.36 vs 6.67) but far less sharply. Training history barely matters: trained vs untrained differ by ~5 points in high-risk rate, and months since training shows no decay pattern. Role and age group show only small differences.
---
## 4. Models
| Step | Settings |
|---|---|
| Features | 8 columns: age group, gender, role, technical background, received security training, months since training (−1 when untrained), security awareness score, security behaviour score |
| Excluded | All three click-rate columns — they correlate 0.999 with each other and the target is built from the high-pressure click rate, so using them would be circular |
| Target | Binary `high_risk` (1 = high-pressure click rate ≥ 0.5, 61.0%) |
| Train / test split | 80/20, `random_state=42`, stratified → train 997, test 250 |
| Main model | `RandomForestClassifier(n_estimators=300, random_state=42)` |
| Comparison model | `LogisticRegression(C=1.0, max_iter=1000)` on the same one-hot encoded features |
---
## 5. Results accuracy
"Verified" is what this project measured by running the code (test set n=250, seed 42). **The verified result: the random forest scores 0.9600 test accuracy (240 of 250 correct), and logistic regression scores 0.9520 (238 of 250).**
| Model | Accuracy | Balanced accuracy | F1 (macro) | ROC-AUC |
|---|---|---|---|---|
| **Random forest** | **0.9600** | 0.9579 | 0.9579 | 0.9938 |
| Logistic regression | 0.9520 | 0.9457 | 0.9491 | 0.9947 |
| Majority baseline (always predict high-risk) | 0.6120 | 0.5000 | 0.3797 | 0.5000 |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, random forest (test set, n=250):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 = low-risk | 0.95 | 0.95 | 0.95 | 97 |
| 1 = high-risk | 0.97 | 0.97 | 0.97 | 153 |
Full table: `outputs/tables/classification_report.csv`.
The majority-class baseline (always predict high-risk) scores **0.6120** on the test set, so 0.9600 is far above it. **But the 96% must not be read as the model learning subtle human-factor patterns.** EDA 12 shows the target is nearly determined by one binary feature: 755 of 803 non-technical participants are high-risk and only 6 of 444 technical participants are. The random forest puts 0.6537 of its total importance on `technical_background` alone, and logistic regression reaches 0.9520 with the same features. The honest claim is narrower: in this dataset, technical background plus awareness score separate high-risk from low-risk participants almost perfectly — which says more about how the survey data is structured than about any general rule for predicting phishing risk. See Limitations.
---
## 6. Model validation
### 6.1 5-fold cross-validation (random forest, training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the training set (n=997). Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Accuracy | 0.9550 | 0.9550 | 0.9698 | 0.9447 | 0.9347 |
**Mean 0.9518, std 0.0119.** The CV mean (0.9518) is close to the test accuracy (0.9600), so the test result is stable across splits — but it inherits the same near-separation described in §5.
### 6.2 Confusion matrix (random forest, test set, n=250; rows = true, columns = predicted)
| | Predicted low-risk (0) | Predicted high-risk (1) |
|---|---|---|
| **True low-risk (0)** | **92** | 5 |
| **True high-risk (1)** | 5 | **148** |
Chart: `outputs/figures/confusion_matrix.png`. Only 10 errors, split evenly between the two classes.
### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| Random forest | **0.9938** |
| Logistic regression | 0.9947 |
Chart: `outputs/figures/roc_curve.png`. Full table: `outputs/tables/roc_auc.csv`. Near-perfect ranking — again, expected when one binary feature nearly separates the classes.
### 6.4 Classification report (random forest, test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for the per-class numbers). Macro-average precision/recall/F1 are 0.96/0.96/0.96; weighted average is 0.96/0.96/0.96.
### 6.5 Feature importance (random forest)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | technical_background | 0.6537 |
| 2 | security_awareness_score | 0.1504 |
| 3 | security_behavior_score | 0.0730 |
| 4 | months_since_training | 0.0365 |
| 5 | age_group_35-44 | 0.0126 |
Everything below rank 4 contributes under 0.013 each. The model is effectively a technical-background rule plus awareness score.
### 6.6 Learning curve (random forest, F1 macro, 3-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 66 | 1.0000 | 0.9405 |
| 215 | 1.0000 | 0.9502 |
| 365 | 1.0000 | 0.9523 |
| 514 | 1.0000 | 0.9491 |
| 664 | 1.0000 | 0.9480 |
Validation F1 is already ~0.94 with 66 training examples and flat afterwards — more data does not help, because the separating feature is already present in a tiny sample.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (29 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | high_risk bar chart (761 vs 486) |
| `eda06_risk_score.png` | Risk score histogram with band boundaries |
| `eda07_missing_values.png` | Missing values per column (318 in months_since_training only) |
| `eda09_age_distribution.png` | Participants by age group |
| `eda10_gender_distribution.png` | Participants by gender |
| `eda11_role_distribution.png` | Participants by role |
| `eda12_tech_by_target.png` | High-risk rate by technical background |
| `eda13_training_by_target.png` | High-risk rate by security training |
| `eda14_months_since_training.png` | Months since training histogram |
| `eda15_awareness.png` | Security awareness score histogram |
| `eda16_behavior.png` | Security behaviour score histogram |
| `eda17_click_normal.png` | Click rate histogram, normal conditions |
| `eda18_click_mild.png` | Click rate histogram, mild pressure |
| `eda19_click_high.png` | Click rate histogram, high pressure |
| `eda20_correlation_heatmap.png` | Correlation heatmap |
| `eda21_awareness_by_target.png` | Awareness score by risk group (boxplot) |
| `eda22_behavior_by_target.png` | Behaviour score by risk group (boxplot) |
| `eda23_age_rate.png` | High-risk rate by age group |
| `eda24_role_rate.png` | High-risk rate by role |
| `eda25_training_rate.png` | High-risk rate by months since training |
| `eda26_risk_by_role.png` | Risk score by role (boxplot) |
| `eda27_click_by_pressure.png` | Mean click rate by pressure level |
| `eda28_riskband_by_role.png` | Risk band mix by role (stacked) |
| `eda29_risk_by_tech_training.png` | Mean risk score: technical background × training |
| `eda30_feature_target_corr.png` | Ranked correlation of each feature with high_risk |
| `confusion_matrix.png` | Confusion matrix, random forest (test set, n=250) |
| `roc_curve.png` | ROC curves (test set) |
| `feature_importance.png` | Top 10 features (random forest) |
| `learning_curve.png` | Learning curve, random forest (F1 macro) |
### Tables — `outputs/tables/` (30 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics |
| `dataset_dtypes.csv` | Column data types |
| `target_distribution.csv` | high_risk counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs per column |
| `unique_counts.csv` | Unique values per column |
| `correlation_matrix.csv` | Full correlation matrix |
| `eda02_head10.csv` | First 10 rows |
| `eda03_tail10.csv` | Last 10 rows |
| `eda06_risk_bands.csv` | Risk band counts and percentages |
| `eda09_age_distribution.csv` | Participants by age group |
| `eda10_gender_distribution.csv` | Participants by gender |
| `eda11_role_distribution.csv` | Participants by role |
| `eda12_tech_by_target.csv` | Crosstab of technical background × high_risk |
| `eda13_training_by_target.csv` | Crosstab of training received × high_risk |
| `eda21_awareness_by_target.csv` | Awareness score stats by high_risk |
| `eda22_behavior_by_target.csv` | Behaviour score stats by high_risk |
| `eda23_age_rate.csv` | High-risk rate by age group |
| `eda24_role_rate.csv` | High-risk rate by role |
| `eda25_training_rate.csv` | High-risk rate by months since training |
| `eda26_risk_by_role.csv` | Risk score stats by role |
| `eda27_click_by_pressure.csv` | Mean click rate by pressure level |
| `eda28_riskband_by_role.csv` | Risk band shares by role |
| `eda29_risk_by_tech_training.csv` | Mean risk score by technical background × training |
| `eda30_feature_target_corr.csv` | Ranked correlation of each feature with high_risk |
| `model_comparison.csv` | Accuracy, balanced accuracy, F1, ROC-AUC — all models |
| `cv_table.csv` | 5-fold CV accuracy per fold (training set) |
| `classification_report.csv` | Precision, recall, F1 per class (random forest) |
| `feature_importance.csv` | Random forest feature importances |
| `learning_curve.csv` | Training / validation F1 by training-set size |
| `roc_auc.csv` | ROC-AUC per model |
### Other files in this folder
| File | Content |
|---|---|
| `human-factor-cyber-risk.ipynb` | **The notebook** — 40 code cells, 0 markdown cells, executed, no errors |
| `data/participant_data.csv` | The dataset (1,247 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **Near-separation by one feature (the main caveat).** Technical background nearly determines the target: 755 of 803 non-technical participants are high-risk and only 6 of 444 technical participants are. The 96% accuracy mostly measures that split, not a general human-factor model. On a population where technical background does not separate risk this cleanly, accuracy would be far lower.
2. **Circular features excluded, but the target is still a threshold.** `high_risk` is a 0.5 threshold on the high-pressure click rate, and the risk score is a weighted mix of the three click rates. Both describe the same behaviour rather than predicting future behaviour.
3. **The three click rates are near-identical.** They correlate 0.999 with each other, so the three "pressure conditions" carry almost no independent information — each participant's click tendency is one latent number scaled by pressure.
4. **Training shows almost no effect.** Trained vs untrained differ by ~5 points in high-risk rate and months since training shows no decay pattern, which is surprising for a training intervention and suggests the training variable is not doing the work it is assumed to do in this data.
5. **Self-reported survey scores.** Awareness and behaviour scores are survey answers, not observed behaviour, so they carry reporting bias.
6. **Single survey, 12 organisations.** Results do not generalise to other organisations, sectors or countries.
7. **Not a security tool.** This is a learning / portfolio notebook. It must not be used to judge individual employees or to make employment or security decisions about people.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 54-human-factor-cyber-risk
# 2. Use the project Python environment (pandas, matplotlib, seaborn, scikit-learn)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
human-factor-cyber-risk.ipynb \
--output human-factor-cyber-risk.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/participant_data.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is a few minutes.
---

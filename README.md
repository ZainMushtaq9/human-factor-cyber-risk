# Human-Factor Cyber Risk — Behaviour-Based Phishing-Click Risk Scoring
An ML notebook, with a full 30-cell EDA,
a behaviour-based cyber risk score per person and a classifier that predicts
high-risk participants from demographics, role, technical background,
training history and awareness/behaviour scores.
- **Dataset:** Participant survey on phishing behaviour — 1,247 participants, security awareness and behaviour scores, phishing click rates under normal, mild-pressure and high-pressure conditions
- **Notebook:** `human-factor-cyber-risk.ipynb` (40 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=250, seed 42)
| Model | Accuracy | Balanced accuracy | F1 (macro) | ROC-AUC |
|---|---|---|---|---|
| **Random forest** | **0.9600** | 0.9579 | 0.9579 | 0.9938 |
| Logistic regression | 0.9520 | 0.9457 | 0.9491 | 0.9947 |
| Majority baseline | 0.6120 | 0.5000 | 0.3797 | 0.5000 |
Per class (random forest): low-risk (0): precision/recall/F1 0.95/0.95/0.95; high-risk (1): 0.97/0.97/0.97. Confusion matrix (test, n=250): [[92, 5], [5, 148]].
5-fold CV (random forest, training set): mean **0.9518**, std 0.0119; fold scores 0.9550, 0.9550, 0.9698, 0.9447, 0.9347. Majority-class baseline: 0.6120.
Risk score: `100 * (0.5 * high-pressure + 0.3 * mild-pressure + 0.2 * normal click rate)`; bands Low 550 (44.1%), Medium 571 (45.8%), High 126 (10.1%). Mean click rate rises with pressure: 0.19 normal → 0.29 mild → 0.56 high.
**Honest caveat:** the 96% is driven almost entirely by one binary feature — technical background nearly separates the target (755 of 803 non-technical participants are high-risk; only 6 of 444 technical participants are) and carries 0.6537 of the random forest's importance. The click-rate columns were excluded from the features because they are circular with the target. See `REPORT.md` §5 and §8.
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Risk score distribution](outputs/figures/eda06_risk_score.png)
![Technical background by target](outputs/figures/eda12_tech_by_target.png)
![Click rate by pressure](outputs/figures/eda27_click_by_pressure.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![Feature importance](outputs/figures/feature_importance.png)
## What's inside
- `human-factor-cyber-risk.ipynb` — clean notebook: 40 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
behaviour-based risk score and bands, random forest + logistic regression, 5-fold CV, confusion matrix, ROC, feature importance, learning curve
- `data/participant_data.csv` — dataset (1,247 rows)
- `outputs/figures/` — 29 PNG charts
- `outputs/tables/` — 30 CSV tables (model comparison, CV, classification report, risk bands, …)
## How to run
```bash
cd 54-human-factor-cyber-risk
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
human-factor-cyber-risk.ipynb \
--output human-factor-cyber-risk.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.

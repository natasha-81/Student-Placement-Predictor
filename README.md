<div align="center">

# 🎓 Campus Placement Prediction
### Model Comparison · SHAP Explainability · Fairness Audit

*A rigorously evaluated ML pipeline — not just a headline accuracy number.*

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-green.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-red.svg)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Demo%20App-ff4b4b.svg)](https://streamlit.io/)

</div>

---

## Overview

Predicts whether a student gets placed based on academic and employability record
data — 10th/12th percentages, degree performance, work experience, MBA scores, and
similar factors. Rather than reporting a single accuracy number, the project is built
around three questions any real ML system needs to answer:

- **Is the model actually good, or did it get lucky on one split?** → cross-validation
- **Why did it make this prediction?** → SHAP explainability
- **Is it fair across demographic groups?** → a formal bias audit

---

## 📊 Results

| Model | CV ROC-AUC | Test ROC-AUC | Recall | Precision |
|---|:---:|:---:|:---:|:---:|
| **Logistic Regression** ⭐ | **0.937 ± 0.024** | 0.917 | 0.838 | 0.886 |
| Random Forest | 0.929 ± 0.016 | 0.932 | 0.973 | 0.818 |
| XGBoost | 0.916 ± 0.027 | 0.906 | 0.946 | 0.833 |

Logistic Regression wins on cross-validated ROC-AUC — the simpler model generalizes
best on this dataset, while the tree ensembles show early signs of overfitting despite
regularization (shallow depth, min leaf size, L2 on XGBoost).

**Fairness audit:** disparate impact ratio (selection rate, male vs. female) = **0.842**
— inside the 0.8 four-fifths threshold used in EEOC adverse-impact analysis, so no
flag, but close enough to be worth monitoring if this were ever used for a real decision.

<details>
<summary><b>📈 View all generated plots</b></summary>

`outputs/` contains 16 generated artifacts:

- `eda_distributions.png`, `eda_categorical_rates.png`, `eda_correlation_heatmap.png` — exploratory analysis
- `roc_curves.png`, `pr_curves.png`, `confusion_matrices.png` — model evaluation
- `calibration_curves.png` — are the predicted probabilities actually trustworthy?
- `shap_summary.png`, `shap_importance_bar.png`, `shap_waterfall_atrisk_student.png` — explainability
- `importance_comparison.png` — Random Forest's built-in importance vs. SHAP (they disagree — and that's the point)
- `learning_curve.png` — would more data even help?
- `fairness_bar_chart.png`, `fairness_audit.csv`, `fairness_summary.txt` — bias audit
- `model_comparison.csv` — full metrics table

</details>

---

## 🗂️ Data

`data/Placement_Data_Full_Class.csv` — 215 student records (academic scores, work
experience, specialization, and placement outcome). Includes genuine missingness:
`salary` is null for students who weren't placed, which is expected, not a data issue.

**Leakage check:** `salary` is dropped before modeling — it only exists *after* the
outcome (for placed students), so including it would leak the target.

---

## 🛠️ Pipeline

1. **Preprocessing** — label-encodes categoricals, standard-scales numerics, stratified 75/25 split.
2. **Model comparison** — Logistic Regression, Random Forest, XGBoost, each scored with
   5-fold stratified cross-validation (CV score treated as primary metric — a single
   test split on this size of data isn't reliable enough on its own).
3. **Evaluation** — ROC curves, PR curves, confusion matrices, calibration curves, F1/recall/precision.
4. **Explainability** — SHAP summary, feature importance, and a per-student waterfall
   plot showing exactly why the model flagged a specific student as high/low risk.
5. **Fairness audit** — selection rate and equal-opportunity (TPR) by gender, plus the
   disparate impact ratio.
6. **Interactive demo** (`app.py`) — Streamlit app with bucketed predictions and a
   live SHAP explanation for each input.

---

## 🚀 Run it

```bash
git clone <this-repo>
cd placement-predictor
pip install -r requirements.txt

python train.py          # full model comparison + evaluation → outputs/
python extra_plots.py    # EDA, calibration, fairness chart, importance comparison, learning curve
streamlit run app.py     # launch the interactive demo locally
```

### Deploying the demo
Push this repo to GitHub, then connect it at [share.streamlit.io](https://share.streamlit.io)
pointing at `app.py` — free hosting, live in a couple of minutes.

---

## 📁 Project structure

```
placement-predictor/
├── app.py                # Streamlit demo (with SHAP explanations per prediction)
├── train.py               # main pipeline: preprocessing → CV → evaluation → SHAP → fairness
├── extra_plots.py         # EDA, calibration, fairness chart, importance comparison, learning curve
├── requirements.txt
├── data/
│   └── Placement_Data_Full_Class.csv
└── outputs/                # all generated plots + metrics (16 files)
```

---

## ⚠️ Scope note

This is trained on 215 records from a single institution, so it's a methodology
demonstration rather than a production career-prediction tool — the live demo
reflects this by returning a **bucketed signal** (Likely / Borderline / Unlikely)
instead of a fake-precise decimal probability, and shows the SHAP reasoning behind
every prediction rather than just the output.

---

## 🧰 Tech stack

`Python` · `pandas` · `scikit-learn` · `XGBoost` · `SHAP` · `matplotlib` / `seaborn` · `Streamlit`

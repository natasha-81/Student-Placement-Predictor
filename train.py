import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve,
                              confusion_matrix, f1_score, average_precision_score)
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
OUT = "/home/claude/outputs_real"
import os
os.makedirs(OUT, exist_ok=True)

# ---------------- Load & prep ----------------
df = pd.read_csv("/home/claude/archive8/Placement_Data_Full_Class.csv")
df = df.drop(columns=['sl_no', 'salary'])  # salary is post-outcome, drop (leakage: only exists if placed)

target = df['status'].map({'Placed': 1, 'Not Placed': 0})
gender_raw = df['gender'].copy()  # keep for fairness audit

cat_cols = ['gender', 'ssc_b', 'hsc_b', 'hsc_s', 'degree_t', 'workex', 'specialisation']
num_cols = ['ssc_p', 'hsc_p', 'degree_p', 'etest_p', 'mba_p']

X = df[cat_cols + num_cols].copy()
encoders = {}
for c in cat_cols:
    le = LabelEncoder()
    X[c] = le.fit_transform(X[c])
    encoders[c] = le

y = target
feature_cols = cat_cols + num_cols

X_train, X_test, y_train, y_test, gtrain, gtest = train_test_split(
    X, y, gender_raw, test_size=0.25, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=feature_cols, index=X_test.index)

print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
print(f"Train class balance: {y_train.value_counts().to_dict()}")

# ---------------- Model comparison (cross-validated, small-N appropriate) ----------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=5, random_state=42),
    "XGBoost": xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05,
                                   reg_lambda=2.0, eval_metric='logloss', random_state=42)
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, model in models.items():
    auc_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring='roc_auc')
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    test_auc = roc_auc_score(y_test, y_proba)
    test_f1 = f1_score(y_test, y_pred)
    test_ap = average_precision_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    recall = tp / (tp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    results[name] = {
        "cv_auc_mean": auc_scores.mean(), "cv_auc_std": auc_scores.std(),
        "test_auc": test_auc, "test_f1": test_f1, "test_ap": test_ap,
        "recall": recall, "precision": precision, "cm": cm, "model": model,
        "y_proba": y_proba, "y_pred": y_pred
    }
    print(f"\n{name}")
    print(f"  CV ROC-AUC: {auc_scores.mean():.4f} (+/- {auc_scores.std():.4f})")
    print(f"  Test ROC-AUC: {test_auc:.4f} | Test AP: {test_ap:.4f} | Test F1: {test_f1:.4f}")
    print(f"  Recall: {recall:.4f} | Precision: {precision:.4f}")
    print(f"  Confusion Matrix:\n{cm}")

comp_df = pd.DataFrame({
    name: {
        "CV ROC-AUC": f"{r['cv_auc_mean']:.4f} ± {r['cv_auc_std']:.4f}",
        "Test ROC-AUC": f"{r['test_auc']:.4f}",
        "Avg Precision (PR-AUC)": f"{r['test_ap']:.4f}",
        "F1": f"{r['test_f1']:.4f}",
        "Recall": f"{r['recall']:.4f}",
        "Precision": f"{r['precision']:.4f}",
    } for name, r in results.items()
}).T
comp_df.to_csv(f"{OUT}/model_comparison.csv")
print("\n=== Model Comparison Table ===")
print(comp_df)

best_model_name = max(results, key=lambda k: results[k]['cv_auc_mean'])
print(f"\nBest model by CV ROC-AUC (more reliable than test on n=54): {best_model_name}")

# ---------------- ROC + PR plots ----------------
plt.figure(figsize=(7, 6))
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r['y_proba'])
    plt.plot(fpr, tpr, label=f"{name} (AUC={r['test_auc']:.3f})")
plt.plot([0, 1], [0, 1], 'k--', alpha=0.3)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Model Comparison (Real Campus Recruitment Data)")
plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT}/roc_curves.png", dpi=150); plt.close()

plt.figure(figsize=(7, 6))
for name, r in results.items():
    prec, rec, _ = precision_recall_curve(y_test, r['y_proba'])
    plt.plot(rec, prec, label=f"{name} (AP={r['test_ap']:.3f})")
plt.xlabel("Recall"); plt.ylabel("Precision")
plt.title("Precision-Recall Curves")
plt.legend(); plt.tight_layout()
plt.savefig(f"{OUT}/pr_curves.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, r) in zip(axes, results.items()):
    sns.heatmap(r['cm'], annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Not Placed', 'Placed'], yticklabels=['Not Placed', 'Placed'])
    ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrices.png", dpi=150); plt.close()

# ---------------- SHAP explainability ----------------
best_model = results[best_model_name]['model']
if best_model_name in ("XGBoost", "Random Forest"):
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test_scaled)
else:
    explainer = shap.LinearExplainer(best_model, X_train_scaled)
    shap_values = explainer.shap_values(X_test_scaled)

if isinstance(shap_values, list):
    shap_values = shap_values[1]
if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

plt.figure()
shap.summary_plot(shap_values, X_test_scaled, show=False)
plt.tight_layout()
plt.savefig(f"{OUT}/shap_summary.png", dpi=150, bbox_inches='tight'); plt.close()

plt.figure()
shap.summary_plot(shap_values, X_test_scaled, plot_type='bar', show=False)
plt.tight_layout()
plt.savefig(f"{OUT}/shap_importance_bar.png", dpi=150, bbox_inches='tight'); plt.close()

# waterfall for one at-risk student (lowest predicted probability)
idx_risk = int(np.argsort(results[best_model_name]['y_proba'])[0])
sv_single = shap_values[idx_risk]
ev = explainer.expected_value
if isinstance(ev, (np.ndarray, list)) and len(np.atleast_1d(ev)) > 1:
    ev = np.atleast_1d(ev)[1]
expl_single = shap.Explanation(values=sv_single, base_values=ev,
                                data=X_test_scaled.iloc[idx_risk], feature_names=feature_cols)
plt.figure()
shap.plots.waterfall(expl_single, show=False)
plt.tight_layout()
plt.savefig(f"{OUT}/shap_waterfall_atrisk_student.png", dpi=150, bbox_inches='tight'); plt.close()

# ---------------- Fairness audit (gender) ----------------
test_df = X_test.copy()
test_df['actual'] = y_test.values
test_df['gender'] = gtest.values
test_df['pred'] = results[best_model_name]['y_pred']
test_df['proba'] = results[best_model_name]['y_proba']

fairness_rows = []
for g in test_df['gender'].unique():
    sub = test_df[test_df['gender'] == g]
    selection_rate = sub['pred'].mean()  # predicted positive rate
    actual_rate = sub['actual'].mean()
    tpr = sub[sub['actual'] == 1]['pred'].mean() if (sub['actual'] == 1).sum() > 0 else np.nan
    fairness_rows.append({
        'gender': g, 'n': len(sub), 'actual_placement_rate': actual_rate,
        'predicted_selection_rate': selection_rate, 'TPR (equal opportunity)': tpr
    })
fair_df = pd.DataFrame(fairness_rows)
fair_df.to_csv(f"{OUT}/fairness_audit.csv", index=False)
print("\n=== Fairness Audit (gender) ===")
print(fair_df)

# Disparate impact ratio: min(selection rate) / max(selection rate); <0.8 flags concern (80% rule)
sr = fair_df.set_index('gender')['predicted_selection_rate']
di_ratio = sr.min() / sr.max() if sr.max() > 0 else np.nan
print(f"\nDisparate Impact Ratio: {di_ratio:.3f} ({'FLAG: below 0.8 four-fifths rule' if di_ratio < 0.8 else 'within four-fifths rule'})")

with open(f"{OUT}/fairness_summary.txt", "w") as f:
    f.write(f"Disparate Impact Ratio (selection rate): {di_ratio:.3f}\n")
    f.write("Four-fifths rule threshold: 0.8 (below this indicates potential adverse impact)\n\n")
    f.write(fair_df.to_string(index=False))

print(f"\nBest model: {best_model_name}")
print("All outputs saved to", OUT)

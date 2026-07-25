import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, learning_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")
OUT = "/home/claude/outputs_real"

# ---------------- Load & prep (same as train.py) ----------------
df = pd.read_csv("/home/claude/archive8/Placement_Data_Full_Class.csv")
df_raw = df.copy()
df = df.drop(columns=['sl_no', 'salary'])
target = df['status'].map({'Placed': 1, 'Not Placed': 0})
gender_raw = df['gender'].copy()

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

# ==========================================================
# 1. EDA — feature distributions by outcome
# ==========================================================
num_plot_cols = ['ssc_p', 'hsc_p', 'degree_p', 'etest_p', 'mba_p']
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
for i, col in enumerate(num_plot_cols):
    sns.kdeplot(data=df_raw, x=col, hue='status', fill=True, alpha=0.4, ax=axes[i], common_norm=False)
    axes[i].set_title(f'{col} by placement status')
axes[-1].axis('off')
plt.suptitle("Feature Distributions by Placement Outcome", y=1.02, fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT}/eda_distributions.png", dpi=150, bbox_inches='tight')
plt.close()

# EDA — categorical placement rates
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()
plot_cat_cols = [c for c in cat_cols if c != 'gender']
for i, col in enumerate(plot_cat_cols):
    rate = df_raw.groupby(col)['status'].apply(lambda s: (s == 'Placed').mean())
    rate.plot(kind='bar', ax=axes[i], color=sns.color_palette("crest", len(rate)))
    axes[i].set_ylabel("Placement rate")
    axes[i].set_title(f'Placement rate by {col}')
    axes[i].tick_params(axis='x', rotation=30)
for j in range(len(plot_cat_cols), len(axes)):
    axes[j].axis('off')
plt.suptitle("Placement Rate by Categorical Feature", y=1.02, fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT}/eda_categorical_rates.png", dpi=150, bbox_inches='tight')
plt.close()

# EDA — correlation heatmap (numeric features + target)
corr_df = df_raw[num_plot_cols].copy()
corr_df['placed'] = (df_raw['status'] == 'Placed').astype(int)
plt.figure(figsize=(7, 6))
sns.heatmap(corr_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0, square=True)
plt.title("Correlation Heatmap — Academic Scores & Placement")
plt.tight_layout()
plt.savefig(f"{OUT}/eda_correlation_heatmap.png", dpi=150)
plt.close()

# ==========================================================
# Train models (needed for calibration / importance / learning curve)
# ==========================================================
log_reg = LogisticRegression(max_iter=1000, random_state=42).fit(X_train_scaled, y_train)
rf = RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=5, random_state=42).fit(X_train_scaled, y_train)
xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05,
                                reg_lambda=2.0, eval_metric='logloss', random_state=42).fit(X_train_scaled, y_train)

# ==========================================================
# 2. Calibration curve
# ==========================================================
plt.figure(figsize=(7, 6))
for name, model in [("Logistic Regression", log_reg), ("Random Forest", rf), ("XGBoost", xgb_model)]:
    proba = model.predict_proba(X_test_scaled)[:, 1]
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=8, strategy='quantile')
    plt.plot(mean_pred, frac_pos, 'o-', label=name)
plt.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Perfectly calibrated')
plt.xlabel("Mean predicted probability")
plt.ylabel("Fraction of actual positives")
plt.title("Calibration Curves — Is 'probability of placement' trustworthy?")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/calibration_curves.png", dpi=150)
plt.close()

# ==========================================================
# 3. Fairness — selection rate by gender (bar chart)
# ==========================================================
fair_df = pd.read_csv(f"{OUT}/fairness_audit.csv")
fig, ax = plt.subplots(figsize=(7, 5))
x = np.arange(len(fair_df))
width = 0.35
ax.bar(x - width/2, fair_df['actual_placement_rate'], width, label='Actual placement rate')
ax.bar(x + width/2, fair_df['predicted_selection_rate'], width, label='Model selection rate')
ax.axhline(y=fair_df['predicted_selection_rate'].max() * 0.8, color='red', linestyle='--',
           alpha=0.6, label='4/5ths rule threshold')
ax.set_xticks(x)
ax.set_xticklabels(fair_df['gender'])
ax.set_ylabel("Rate")
ax.set_title("Fairness Audit: Placement & Selection Rate by Gender")
ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/fairness_bar_chart.png", dpi=150)
plt.close()

# ==========================================================
# 4. Feature importance comparison: RF built-in vs SHAP
# ==========================================================
rf_importance = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)

explainer = shap.TreeExplainer(rf)
sv = explainer.shap_values(X_test_scaled)
if isinstance(sv, list):
    sv = sv[1]
if sv.ndim == 3:
    sv = sv[:, :, 1]
shap_importance = pd.Series(np.abs(sv).mean(axis=0), index=feature_cols).sort_values(ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
rf_importance.sort_values().plot(kind='barh', ax=axes[0], color='steelblue')
axes[0].set_title("Random Forest: Built-in (Gini) Importance")
shap_importance.sort_values().plot(kind='barh', ax=axes[1], color='indianred')
axes[1].set_title("Random Forest: Mean |SHAP value|")
plt.suptitle("Feature Importance: Built-in vs SHAP (they can disagree — SHAP accounts for interactions/direction)", y=1.03)
plt.tight_layout()
plt.savefig(f"{OUT}/importance_comparison.png", dpi=150, bbox_inches='tight')
plt.close()

# ==========================================================
# 5. Learning curve (n=215 — is more data likely to help?)
# ==========================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
train_sizes, train_scores, val_scores = learning_curve(
    LogisticRegression(max_iter=1000, random_state=42),
    X_train_scaled, y_train, cv=cv, scoring='roc_auc',
    train_sizes=np.linspace(0.2, 1.0, 8), random_state=42
)
plt.figure(figsize=(7, 6))
plt.plot(train_sizes, train_scores.mean(axis=1), 'o-', label='Training score')
plt.plot(train_sizes, val_scores.mean(axis=1), 'o-', label='Cross-validation score')
plt.fill_between(train_sizes, val_scores.mean(axis=1) - val_scores.std(axis=1),
                  val_scores.mean(axis=1) + val_scores.std(axis=1), alpha=0.15)
plt.xlabel("Training set size")
plt.ylabel("ROC-AUC")
plt.title("Learning Curve (Logistic Regression) — Would more data help?")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/learning_curve.png", dpi=150)
plt.close()

print("All extra plots saved to", OUT)
print("New files: eda_distributions.png, eda_categorical_rates.png, eda_correlation_heatmap.png,")
print("           calibration_curves.png, fairness_bar_chart.png, importance_comparison.png, learning_curve.png")

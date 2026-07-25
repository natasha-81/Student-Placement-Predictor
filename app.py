import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Placement Signal Explorer", page_icon="🎓", layout="centered")

# ---------------------------------------------------------
# Load & train (small, fast — retrains on every cold start)
# ---------------------------------------------------------
@st.cache_resource
def load_and_train():
    df = pd.read_csv("data/Placement_Data_Full_Class.csv")
    df = df.drop(columns=['sl_no', 'salary'])
    target = df['status'].map({'Placed': 1, 'Not Placed': 0})

    cat_cols = ['gender', 'ssc_b', 'hsc_b', 'hsc_s', 'degree_t', 'workex', 'specialisation']
    num_cols = ['ssc_p', 'hsc_p', 'degree_p', 'etest_p', 'mba_p']
    X = df[cat_cols + num_cols].copy()

    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        X[c] = le.fit_transform(X[c])
        encoders[c] = le

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=cat_cols + num_cols)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_scaled, target)

    explainer = shap.LinearExplainer(model, X_scaled)

    return model, scaler, encoders, cat_cols, num_cols, explainer, X_scaled


model, scaler, encoders, cat_cols, num_cols, explainer, X_train_scaled = load_and_train()

# ---------------------------------------------------------
# Header + disclaimer (not optional — always visible)
# ---------------------------------------------------------
st.title("🎓 Placement Signal Explorer")
st.warning(
    "**This is a methodology demo, not a career prediction tool.** "
    "It's trained on 215 real records from a single institution (Jain University, 2020). "
    "That's enough to demonstrate a rigorous ML pipeline — cross-validation, SHAP explainability, "
    "a fairness audit — but nowhere near enough to make trustworthy predictions about you specifically. "
    "Treat outputs as a directional signal, not a verdict."
)

st.markdown(
    "Enter academic details below to see how this class of model reasons about placement likelihood, "
    "and which factors it weighs most heavily for *this specific profile*."
)

# ---------------------------------------------------------
# Input form
# ---------------------------------------------------------
with st.form("student_form"):
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", encoders['gender'].classes_)
        ssc_p = st.slider("10th (SSC) %", 40.0, 100.0, 70.0)
        ssc_b = st.selectbox("SSC Board", encoders['ssc_b'].classes_)
        hsc_p = st.slider("12th (HSC) %", 40.0, 100.0, 70.0)
        hsc_b = st.selectbox("HSC Board", encoders['hsc_b'].classes_)
        hsc_s = st.selectbox("HSC Stream", encoders['hsc_s'].classes_)
        workex = st.selectbox("Work Experience", encoders['workex'].classes_)
    with col2:
        degree_p = st.slider("Degree %", 40.0, 100.0, 70.0)
        degree_t = st.selectbox("Degree Type", encoders['degree_t'].classes_)
        etest_p = st.slider("Employability Test %", 0.0, 100.0, 70.0)
        specialisation = st.selectbox("MBA Specialisation", encoders['specialisation'].classes_)
        mba_p = st.slider("MBA %", 40.0, 100.0, 65.0)

    submitted = st.form_submit_button("Get Signal", use_container_width=True)

# ---------------------------------------------------------
# Prediction — bucketed, not fake-precise
# ---------------------------------------------------------
if submitted:
    raw = {
        'gender': gender, 'ssc_b': ssc_b, 'hsc_b': hsc_b, 'hsc_s': hsc_s,
        'degree_t': degree_t, 'workex': workex, 'specialisation': specialisation,
        'ssc_p': ssc_p, 'hsc_p': hsc_p, 'degree_p': degree_p,
        'etest_p': etest_p, 'mba_p': mba_p
    }
    row = pd.DataFrame([raw])
    for c in cat_cols:
        row[c] = encoders[c].transform(row[c])
    row = row[cat_cols + num_cols]
    row_scaled = pd.DataFrame(scaler.transform(row), columns=cat_cols + num_cols)

    proba = model.predict_proba(row_scaled)[0, 1]

    # Bucket instead of showing a fake-precise percentage
    if proba >= 0.7:
        bucket, color = "Likely", "green"
    elif proba >= 0.4:
        bucket, color = "Borderline", "orange"
    else:
        bucket, color = "Unlikely", "red"

    st.markdown(f"### Signal: :{color}[{bucket}]")
    st.caption(
        f"Raw model score: {proba:.2f} — shown as a range, not a decimal-precision probability, "
        "because a 215-row model can't support that level of precision."
    )

    # SHAP explanation for this specific input
    st.subheader("Why the model said this")
    sv = explainer.shap_values(row_scaled)
    if isinstance(sv, list):
        sv = sv[1]
    expl = shap.Explanation(
        values=sv[0], base_values=explainer.expected_value,
        data=row_scaled.iloc[0], feature_names=cat_cols + num_cols
    )
    fig = plt.figure()
    shap.plots.waterfall(expl, show=False)
    st.pyplot(fig)
    st.caption(
        "Each bar shows how much that factor pushed the score up or down for this specific profile, "
        "relative to the average student in the training data."
    )

st.divider()
st.caption(
    "Built as a methodology demonstration: model comparison (Logistic Regression / Random Forest / XGBoost), "
    "5-fold cross-validation, SHAP explainability, and a gender fairness audit (disparate impact ratio 0.84, "
    "within the four-fifths threshold). Full writeup and code in the project README."
)

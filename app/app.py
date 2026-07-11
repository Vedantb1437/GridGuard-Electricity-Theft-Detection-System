"""
app.py — Streamlit Dashboard for Electricity Theft Detection
Run: streamlit run app/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
import shap

# ── Paths ──────────────────────────────────────────────────────────────────
BASE      = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_DIR  = os.path.join(BASE, 'data')
MODEL_DIR = os.path.join(BASE, 'models')
OUT_DIR   = os.path.join(BASE, 'outputs')

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Electricity Theft Detection",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Electricity Theft Detection Dashboard")
st.markdown("Smart Grid Anomaly Detection using Machine Learning (SGCC Dataset)")

# ── Load model + data ──────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model         = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
    scaler        = joblib.load(os.path.join(DATA_DIR,  'scaler.pkl'))
    feature_names = joblib.load(os.path.join(DATA_DIR,  'feature_names.pkl'))
    return model, scaler, feature_names

@st.cache_data
def load_test_data():
    X_test  = np.load(os.path.join(DATA_DIR, 'X_test.npy'))
    y_test  = np.load(os.path.join(DATA_DIR, 'y_test.npy'))
    y_proba = np.load(os.path.join(DATA_DIR, 'y_proba_xgb.npy'))
    y_pred  = np.load(os.path.join(DATA_DIR, 'y_pred_xgb.npy'))
    return X_test, y_test, y_proba, y_pred

try:
    model, scaler, feature_names = load_artifacts()
    X_test, y_test, y_proba, y_pred = load_test_data()
    artifacts_loaded = True
except Exception as e:
    st.warning(f"Models not found. Please run `python src/preprocess.py` and `python src/train.py` first.\n\n{e}")
    artifacts_loaded = False

# ── Sidebar ────────────────────────────────────────────────────────────────
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", [
    "📊 Dataset Overview",
    "🎯 Model Performance",
    "🔍 Predict Consumer",
])

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1: Dataset Overview
# ═══════════════════════════════════════════════════════════════════════════
if page == "📊 Dataset Overview":
    st.header("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Consumers", "42,372")
    col2.metric("Days of Data", "1,034")
    col3.metric("Theft Cases", "3,615 (8.53%)")
    col4.metric("Missing Values", "~25.6%")

    st.subheader("Class Distribution")
    fig, ax = plt.subplots(figsize=(5, 3))
    labels = ['Normal (91.47%)', 'Theft (8.53%)']
    sizes  = [38757, 3615]
    colors = ['#4C9BE8', '#E85C5C']
    ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax.set_title("Consumer Class Distribution")
    st.pyplot(fig)
    plt.close()

    st.subheader("Feature Engineering Summary")
    st.markdown("""
    Features extracted per consumer:
    - **Statistical**: mean, std, min, max, median, total consumption
    - **Variability**: coefficient of variation, range, skewness, kurtosis
    - **Temporal**: monthly averages (12 months), trend slope
    - **Behavioral**: zero-consumption ratio, peak/off-peak ratio, missing rate
    """)

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2: Model Performance
# ═══════════════════════════════════════════════════════════════════════════
elif page == "🎯 Model Performance":
    st.header("Model Performance")
 
    if artifacts_loaded:
        from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
        from PIL import Image
        import io
 
        def load_image(path):
            """Convert RGBA PNG to RGB so Streamlit renders correctly."""
            img = Image.open(path).convert('RGB')
            buf = io.BytesIO()
            img.save(buf, format='PNG')
            buf.seek(0)
            return buf
 
        auc_score = roc_auc_score(y_test, y_proba)
        f1        = f1_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall    = recall_score(y_test, y_pred)
 
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("AUC-ROC",   f"{auc_score:.4f}")
        col2.metric("F1 Score",  f"{f1:.4f}")
        col3.metric("Precision", f"{precision:.4f}")
        col4.metric("Recall",    f"{recall:.4f}")
 
        st.markdown("---")
 
        BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        OUT_DIR = os.path.join(BASE, 'outputs')
 
        roc_path = os.path.join(OUT_DIR, 'roc_curve.png')
        cm_path  = os.path.join(OUT_DIR, 'confusion_matrix_xgboost.png')
        pr_path  = os.path.join(OUT_DIR, 'precision_recall_curve.png')
        th_path  = os.path.join(OUT_DIR, 'threshold_analysis.png')
 
        col_a, col_b = st.columns(2)
        if os.path.exists(roc_path):
            col_a.image(load_image(roc_path), caption="ROC Curve", use_column_width=True)
        else:
            col_a.warning("ROC Curve not found — run training pipeline first")
 
        if os.path.exists(cm_path):
            col_b.image(load_image(cm_path), caption="Confusion Matrix", use_column_width=True)
        else:
            col_b.warning("Confusion Matrix not found — run training pipeline first")
 
        col_c, col_d = st.columns(2)
        if os.path.exists(pr_path):
            col_c.image(load_image(pr_path), caption="Precision-Recall Curve", use_column_width=True)
        else:
            col_c.warning("Precision-Recall Curve not found — run training pipeline first")
 
        if os.path.exists(th_path):
            col_d.image(load_image(th_path), caption="Threshold Analysis", use_column_width=True)
        else:
            col_d.warning("Threshold Analysis not found — run training pipeline first")      

        # ── Threshold Tuning Slider ───────────────────────────────────────────
        st.markdown("---")
        st.subheader("Threshold Tuning")
        threshold = st.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.01)
        y_pred_t  = (y_proba >= threshold).astype(int)
        f1_t      = f1_score(y_test, y_pred_t, zero_division=0)
        prec_t    = precision_score(y_test, y_pred_t, zero_division=0)
        rec_t     = recall_score(y_test, y_pred_t, zero_division=0)

        c1, c2, c3 = st.columns(3)
        c1.metric("F1 @ threshold", f"{f1_t:.4f}")
        c2.metric("Precision",      f"{prec_t:.4f}")
        c3.metric("Recall",         f"{rec_t:.4f}")

    else:
        st.warning("⚠️ Model artifacts not loaded. Please run the training pipeline first.")

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3: Predict Consumer
# ═══════════════════════════════════════════════════════════════════════════
elif page == "🔍 Predict Consumer":
    st.header("Predict Theft for a Consumer")

    if artifacts_loaded:
        st.subheader("Select a test consumer")
        consumer_idx = st.number_input(
            "Consumer index (0 to N-1)", min_value=0,
            max_value=len(X_test)-1, value=0, step=1
        )

        X_sample = X_test[consumer_idx:consumer_idx+1]
        prob     = model.predict_proba(X_sample)[0][1]
        pred     = model.predict(X_sample)[0]
        actual   = y_test[consumer_idx]

        col1, col2, col3 = st.columns(3)
        col1.metric("Theft Probability", f"{prob:.4f}")
        col2.metric("Prediction", "THEFT" if pred == 1 else "Normal")
        col3.metric("Actual Label", "THEFT" if actual == 1 else "Normal")

        # Gauge chart
        fig, ax = plt.subplots(figsize=(5, 2))
        color = '#E85C5C' if prob > 0.5 else '#4CAF50'
        ax.barh(['Risk Score'], [prob], color=color, height=0.4)
        ax.barh(['Risk Score'], [1 - prob], left=[prob], color='#ddd', height=0.4)
        ax.axvline(0.5, color='gray', linestyle='--', lw=1)
        ax.set_xlim(0, 1)
        ax.set_xlabel('Theft Probability')
        ax.set_title(f'Risk Score: {prob:.2%}')
        st.pyplot(fig)
        plt.close()

        st.subheader("Feature Values")
        feat_df = pd.DataFrame({
            'Feature': feature_names,
            'Value (scaled)': X_sample[0]
        }).sort_values('Value (scaled)', ascending=False).head(15)
        st.dataframe(feat_df, use_container_width=True)


    
st.sidebar.markdown("---")
st.sidebar.markdown("Built with XGBoost + SMOTE ")
st.sidebar.markdown("Dataset: SGCC (42,372 consumers)")

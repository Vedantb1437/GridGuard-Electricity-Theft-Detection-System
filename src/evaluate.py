"""
evaluate.py
-----------
Generates evaluation plots: ROC curve, Precision-Recall curve,
Confusion Matrix, and SHAP feature importance.
Saves all plots to outputs/ directory.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', 'data')
MODELS_DIR  = os.path.join(os.path.dirname(__file__), '..', 'models')
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')

from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report
)


def plot_roc_curve(y_test, y_proba_xgb, y_proba_rf):
    fpr_x, tpr_x, _ = roc_curve(y_test, y_proba_xgb)
    fpr_r, tpr_r, _ = roc_curve(y_test, y_proba_rf)
    auc_x = auc(fpr_x, tpr_x)
    auc_r = auc(fpr_r, tpr_r)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr_x, tpr_x, label=f'XGBoost (AUC = {auc_x:.3f})', color='steelblue', lw=2)
    ax.plot(fpr_r, tpr_r, label=f'Random Forest (AUC = {auc_r:.3f})', color='darkorange', lw=2)
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve - Electricity Theft Detection')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, 'roc_curve.png')
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {path}")


def plot_precision_recall(y_test, y_proba_xgb, y_proba_rf):
    prec_x, rec_x, _ = precision_recall_curve(y_test, y_proba_xgb)
    prec_r, rec_r, _ = precision_recall_curve(y_test, y_proba_rf)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(rec_x, prec_x, label='XGBoost', color='steelblue', lw=2)
    ax.plot(rec_r, prec_r, label='Random Forest', color='darkorange', lw=2)
    ax.axhline(y=y_test.mean(), color='gray', linestyle='--', lw=1, label='Baseline')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve - Electricity Theft Detection')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, 'precision_recall_curve.png')
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {path}")


def plot_confusion_matrix(y_test, y_pred, model_name='XGBoost'):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Theft'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(f'Confusion Matrix - {model_name}')
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, f'confusion_matrix_{model_name.lower()}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {path}")




def plot_threshold_analysis(y_test, y_proba):
    thresholds = np.linspace(0.1, 0.9, 80)
    f1s, precs, recs = [], [], []

    from sklearn.metrics import f1_score, precision_score, recall_score
    for t in thresholds:
        y_pred_t = (y_proba >= t).astype(int)
        f1s.append(f1_score(y_test, y_pred_t, zero_division=0))
        precs.append(precision_score(y_test, y_pred_t, zero_division=0))
        recs.append(recall_score(y_test, y_pred_t, zero_division=0))

    best_t = thresholds[np.argmax(f1s)]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, f1s,   label='F1 Score',  color='steelblue', lw=2)
    ax.plot(thresholds, precs, label='Precision',  color='green', lw=2)
    ax.plot(thresholds, recs,  label='Recall',     color='orange', lw=2)
    ax.axvline(best_t, color='red', linestyle='--', label=f'Best threshold = {best_t:.2f}')
    ax.set_xlabel('Decision Threshold')
    ax.set_ylabel('Score')
    ax.set_title('Threshold Analysis - XGBoost')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, 'threshold_analysis.png')
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {path}  |  Best threshold: {best_t:.2f}")


def evaluate_pipeline():
    print("=" * 50)
    print("EVALUATION PIPELINE")
    print("=" * 50)

    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # Load
    y_test      = np.load(os.path.join(DATA_DIR, 'y_test.npy'))
    X_test      = np.load(os.path.join(DATA_DIR, 'X_test.npy'))
    y_pred_xgb  = np.load(os.path.join(DATA_DIR, 'y_pred_xgb.npy'))
    y_proba_xgb = np.load(os.path.join(DATA_DIR, 'y_proba_xgb.npy'))
    y_pred_rf   = np.load(os.path.join(DATA_DIR, 'y_pred_rf.npy'))
    y_proba_rf  = np.load(os.path.join(DATA_DIR, 'y_proba_rf.npy'))

    xgb_model    = joblib.load(os.path.join(MODELS_DIR, 'xgboost_model.pkl'))
    feature_names = joblib.load(os.path.join(DATA_DIR, 'feature_names.pkl'))

    print("\n[1] Plotting ROC Curves...")
    plot_roc_curve(y_test, y_proba_xgb, y_proba_rf)

    print("\n[2] Plotting Precision-Recall Curves...")
    plot_precision_recall(y_test, y_proba_xgb, y_proba_rf)

    print("\n[3] Confusion Matrices...")
    plot_confusion_matrix(y_test, y_pred_xgb, 'XGBoost')
    plot_confusion_matrix(y_test, y_pred_rf,  'RandomForest')


    print("\n[5] Threshold Analysis...")
    plot_threshold_analysis(y_test, y_proba_xgb)

    print("\n[6] Final Classification Report (XGBoost):")
    print(classification_report(y_test, y_pred_xgb, target_names=['Normal', 'Theft']))

    print(f"\nAll plots saved to {OUTPUTS_DIR}")
    print("Evaluation complete!")


if __name__ == '__main__':
    evaluate_pipeline()

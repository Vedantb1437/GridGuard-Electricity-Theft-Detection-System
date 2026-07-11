"""
train.py
--------
Trains XGBoost and Random Forest models with SMOTE.
Saves best model to models/ directory.
"""

import numpy as np
import joblib
import os
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, f1_score, classification_report

DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


def load_processed_data():
    X_train = np.load(os.path.join(DATA_DIR, 'X_train.npy'))
    X_test  = np.load(os.path.join(DATA_DIR, 'X_test.npy'))
    y_train = np.load(os.path.join(DATA_DIR, 'y_train.npy'))
    y_test  = np.load(os.path.join(DATA_DIR, 'y_test.npy'))
    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train, random_state=42):
    print(f"  Before SMOTE - Class 0: {(y_train==0).sum()}, Class 1: {(y_train==1).sum()}")
    smote = SMOTE(random_state=random_state, k_neighbors=5)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    print(f"  After  SMOTE - Class 0: {(y_res==0).sum()},  Class 1: {(y_res==1).sum()}")
    return X_res, y_res


def train_xgboost(X_train, y_train):
    print("\n  Training XGBoost...")
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train, verbose=False)
    return model


def train_random_forest(X_train, y_train):
    print("\n  Training Random Forest...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, name="Model"):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_proba)
    f1  = f1_score(y_test, y_pred)

    print(f"\n  [{name}] AUC-ROC: {auc:.4f} | F1: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Theft']))
    return auc, f1


def cross_validate(model, X, y, name="Model", cv=5):
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring='roc_auc', n_jobs=-1)
    print(f"  [{name}] {cv}-Fold CV AUC: {scores.mean():.4f} ± {scores.std():.4f}")
    return scores


def train_pipeline():
    print("=" * 50)
    print("TRAINING PIPELINE")
    print("=" * 50)

    print("\n[1] Loading processed data...")
    X_train, X_test, y_train, y_test = load_processed_data()
    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    print("\n[2] Applying SMOTE to training set...")
    X_res, y_res = apply_smote(X_train, y_train)

    print("\n[3] Training models...")
    xgb_model = train_xgboost(X_res, y_res)
    rf_model  = train_random_forest(X_res, y_res)

    print("\n[4] Evaluating on test set...")
    xgb_auc, xgb_f1 = evaluate_model(xgb_model, X_test, y_test, "XGBoost")
    rf_auc,  rf_f1  = evaluate_model(rf_model,  X_test, y_test, "Random Forest")

    print("\n[5] Selecting best model...")
    best_model = xgb_model if xgb_auc >= rf_auc else rf_model
    best_name  = "XGBoost" if xgb_auc >= rf_auc else "RandomForest"
    print(f"  Best model: {best_name}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(xgb_model,  os.path.join(MODELS_DIR, 'xgboost_model.pkl'))
    joblib.dump(rf_model,   os.path.join(MODELS_DIR, 'rf_model.pkl'))
    joblib.dump(best_model, os.path.join(MODELS_DIR, 'best_model.pkl'))

    # Save test predictions for evaluate.py
    np.save(os.path.join(DATA_DIR, 'y_pred_xgb.npy'),   xgb_model.predict(X_test))
    np.save(os.path.join(DATA_DIR, 'y_proba_xgb.npy'),  xgb_model.predict_proba(X_test)[:, 1])
    np.save(os.path.join(DATA_DIR, 'y_pred_rf.npy'),    rf_model.predict(X_test))
    np.save(os.path.join(DATA_DIR, 'y_proba_rf.npy'),   rf_model.predict_proba(X_test)[:, 1])

    print(f"\nModels saved to {MODELS_DIR}")
    print("Training complete!")


if __name__ == '__main__':
    train_pipeline()

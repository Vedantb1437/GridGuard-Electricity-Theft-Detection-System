"""
predict.py
----------
Predict theft probability for new consumers.
Usage:
    python src/predict.py --input new_consumers.csv
    python src/predict.py --demo   (runs on 10 random test samples)
"""

import numpy as np
import pandas as pd
import joblib
import os
import argparse

DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


def load_model_and_scaler():
    model  = joblib.load(os.path.join(MODELS_DIR, 'best_model.pkl'))
    scaler = joblib.load(os.path.join(DATA_DIR, 'scaler.pkl'))
    return model, scaler


def predict_from_features(X_raw):
    """
    X_raw: numpy array of already-engineered features (unscaled).
    Returns dict with predictions and probabilities.
    """
    model, scaler = load_model_and_scaler()
    X_scaled = scaler.transform(X_raw)
    y_pred   = model.predict(X_scaled)
    y_proba  = model.predict_proba(X_scaled)[:, 1]

    results = []
    for i, (pred, prob) in enumerate(zip(y_pred, y_proba)):
        risk = "HIGH RISK - Theft Suspected" if pred == 1 else "Normal"
        results.append({
            'consumer_index': i,
            'prediction': pred,
            'theft_probability': round(float(prob), 4),
            'risk_label': risk
        })

    return pd.DataFrame(results)


def demo_predict():
    """Run prediction on 10 random test samples."""
    X_test = np.load(os.path.join(DATA_DIR, 'X_test.npy'))
    y_test = np.load(os.path.join(DATA_DIR, 'y_test.npy'))

    # Pick 5 normal + 5 theft samples
    idx_normal = np.where(y_test == 0)[0][:5]
    idx_theft  = np.where(y_test == 1)[0][:5]
    idx        = np.concatenate([idx_normal, idx_theft])

    X_sample = X_test[idx]
    y_actual = y_test[idx]

    model, scaler = load_model_and_scaler()
    y_pred  = model.predict(X_sample)
    y_proba = model.predict_proba(X_sample)[:, 1]

    print("\n{'Consumer':<12} {'Actual':<10} {'Predicted':<12} {'Theft Prob':<12} {'Correct?'}")
    print("-" * 60)
    for i, (actual, pred, prob) in enumerate(zip(y_actual, y_pred, y_proba)):
        correct = "YES" if actual == pred else "NO"
        label_a = "Theft"  if actual == 1 else "Normal"
        label_p = "Theft"  if pred   == 1 else "Normal"
        print(f"  {i+1:<10} {label_a:<10} {label_p:<12} {prob:<12.4f} {correct}")


def predict_from_csv(csv_path):
    """
    CSV should have same format as data.csv (CONS_NO, daily columns).
    Applies same feature engineering as preprocess.py.
    """
    from preprocess import sort_date_columns, impute_missing, clip_outliers, engineer_features

    df = pd.read_csv(csv_path)
    if 'FLAG' not in df.columns:
        df['FLAG'] = -1  # unknown

    df = sort_date_columns(df)
    df = impute_missing(df)
    df = clip_outliers(df)
    features = engineer_features(df)

    X = features.drop(['CONS_NO', 'FLAG'], axis=1).values
    results = predict_from_features(X)
    results.insert(0, 'CONS_NO', df['CONS_NO'].values)
    print(results.to_string(index=False))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo',  action='store_true', help='Run demo on test samples')
    parser.add_argument('--input', type=str, default=None, help='Path to new consumer CSV')
    args = parser.parse_args()

    if args.demo:
        demo_predict()
    elif args.input:
        predict_from_csv(args.input)
    else:
        print("Use --demo or --input <path>")
        demo_predict()

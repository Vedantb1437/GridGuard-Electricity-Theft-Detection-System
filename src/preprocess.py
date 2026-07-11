"""
preprocess.py
-------------
Loads raw SGCC data.csv, cleans it, engineers features,
and saves X_train, X_test, y_train, y_test as .npy files.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'data.csv')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


def load_data(path=DATA_PATH):
    print("Loading dataset...")
    df = pd.read_csv(path)
    print(f"  Shape: {df.shape}")
    print(f"  Theft cases: {df['FLAG'].sum()} ({df['FLAG'].mean()*100:.2f}%)")
    return df


def sort_date_columns(df):
    meta_cols = ['CONS_NO', 'FLAG']
    date_cols = [c for c in df.columns if c not in meta_cols]
    date_cols_sorted = sorted(date_cols, key=lambda x: pd.to_datetime(x, format='%Y/%m/%d'))
    return df[meta_cols + date_cols_sorted]


def impute_missing(df):
    meta_cols = ['CONS_NO', 'FLAG']
    date_cols = [c for c in df.columns if c not in meta_cols]
    data = df[date_cols].copy()

    row_means = data.mean(axis=1)
    for col in date_cols:
        mask = data[col].isna()
        data.loc[mask, col] = row_means[mask]

    data.fillna(0, inplace=True)
    df[date_cols] = data

    print(f"  Missing after imputation: {df[date_cols].isnull().sum().sum()}")
    return df


def clip_outliers(df, lower=0, upper=99.9):
    meta_cols = ['CONS_NO', 'FLAG']
    date_cols = [c for c in df.columns if c not in meta_cols]
    cap = np.percentile(df[date_cols].values.flatten(), upper)
    df[date_cols] = df[date_cols].clip(lower=lower, upper=cap)
    print(f"  Clipped upper bound: {cap:.2f} kWh")
    return df


def engineer_features(df):
    from scipy.stats import skew, kurtosis

    meta_cols = ['CONS_NO', 'FLAG']
    date_cols = [c for c in df.columns if c not in meta_cols]

    data = df[date_cols].values
    n = data.shape[1]

    features = pd.DataFrame()
    features['CONS_NO'] = df['CONS_NO'].values
    features['FLAG'] = df['FLAG'].values

    features['mean_consumption'] = np.mean(data, axis=1)
    features['std_consumption'] = np.std(data, axis=1)
    features['min_consumption'] = np.min(data, axis=1)
    features['max_consumption'] = np.max(data, axis=1)
    features['median_consumption'] = np.median(data, axis=1)
    features['total_consumption'] = np.sum(data, axis=1)

    features['cv'] = np.where(
        features['mean_consumption'] > 1e-6,
        features['std_consumption'] / features['mean_consumption'],
        0
    )

    features['range_consumption'] = (
        features['max_consumption'] - features['min_consumption']
    )

    features['skewness'] = [
        0 if np.std(row) == 0 else skew(row, bias=False)
        for row in data
    ]

    features['kurtosis'] = [
        0 if np.std(row) == 0 else kurtosis(row, bias=False)
        for row in data
    ]

    raw_data = df[date_cols].copy()
    features['missing_ratio'] = raw_data.isnull().sum(axis=1) / n
    features['zero_ratio'] = (data == 0).sum(axis=1) / n

    x = np.arange(n)
    features['trend_slope'] = [
        np.polyfit(x, row, 1)[0] if np.std(row) > 0 else 0
        for row in data
    ]

    date_col_names = pd.to_datetime(date_cols, format='%Y/%m/%d')
    month_map = {}
    for col, dt in zip(date_cols, date_col_names):
        month_map.setdefault(dt.month, []).append(col)

    for month in range(1, 13):
        cols = month_map.get(month, [])
        if cols:
            features[f'avg_month_{month:02d}'] = df[cols].mean(axis=1).values
        else:
            features[f'avg_month_{month:02d}'] = 0

    sorted_data = np.sort(data, axis=1)
    top10 = sorted_data[:, int(0.9 * n):].mean(axis=1)
    bot10 = sorted_data[:, :int(0.1 * n)].mean(axis=1) + 1e-6
    features['peak_offpeak_ratio'] = top10 / bot10

    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    features.fillna(0, inplace=True)

    print(f"  Feature matrix shape: {features.shape}")
    print(f"  NaNs after feature engineering: {features.isna().sum().sum()}")

    return features


def preprocess_pipeline(path=DATA_PATH):
    print("=" * 50)
    print("PREPROCESSING PIPELINE")
    print("=" * 50)

    df = load_data(path)
    print("\n[1] Sorting date columns...")
    df = sort_date_columns(df)

    print("\n[2] Imputing missing values...")
    df = impute_missing(df)

    print("\n[3] Clipping outliers...")
    df = clip_outliers(df)

    print("\n[4] Engineering features...")
    features = engineer_features(df)

    X = features.drop(['CONS_NO', 'FLAG'], axis=1).values
    y = features['FLAG'].values

    print("\n[5] Train/Test split (80/20, stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"  Train: {X_train.shape}, Test: {X_test.shape}")

    print("\n[6] Scaling features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    print("NaNs in X_train:", np.isnan(X_train).sum())
    print("NaNs in X_test :", np.isnan(X_test).sum())

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    np.save(os.path.join(OUTPUT_DIR, 'X_train.npy'), X_train)
    np.save(os.path.join(OUTPUT_DIR, 'X_test.npy'), X_test)
    np.save(os.path.join(OUTPUT_DIR, 'y_train.npy'), y_train)
    np.save(os.path.join(OUTPUT_DIR, 'y_test.npy'), y_test)

    feature_names = features.drop(['CONS_NO', 'FLAG'], axis=1).columns.tolist()
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, 'scaler.pkl'))
    joblib.dump(feature_names, os.path.join(OUTPUT_DIR, 'feature_names.pkl'))

    print("\nPreprocessing complete!")
    return X_train, X_test, y_train, y_test, feature_names


if __name__ == '__main__':
    preprocess_pipeline()

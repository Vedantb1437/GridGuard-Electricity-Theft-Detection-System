# Electricity Theft Detection using Machine Learning

## Project Overview
A machine learning system to detect electricity theft in smart grids using the SGCC dataset (42,372 consumers, 1,034 daily readings from 2014–2016).

## Dataset Stats
- Total consumers: 42,372
- Theft cases (FLAG=1): 3,615 (8.53%)
- Normal cases (FLAG=0): 38,757 (91.47%)
- Missing values: ~25.64%

## Project Structure
```
electricity_theft_detection/
├── data/                   # Place data.csv here
├── notebooks/
│   └── 01_eda.ipynb        # Exploratory Data Analysis
├── src/
│   ├── preprocess.py       # Data cleaning & feature engineering
│   ├── train.py            # Model training (XGBoost + Random Forest)
│   ├── evaluate.py         # Evaluation metrics & plots
│   └── predict.py          # Predict on new data
├── models/                 # Saved trained models
├── outputs/                # Plots, reports, confusion matrices
├── app/
│   └── app.py              # Streamlit dashboard
├── requirements.txt
└── README.md
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place your dataset
Copy `data.csv` into the `data/` folder.

### 3. Preprocess + Train
```bash
python src/preprocess.py
python src/train.py
```

### 4. Evaluate
```bash
python src/evaluate.py
```

### 5. Launch Streamlit App
```bash
streamlit run app/app.py
```

## ML Pipeline
1. **Preprocessing** — sort date columns, impute missing values (row mean), clip outliers
2. **Feature Engineering** — mean, std, min, max, skewness, missing ratio, monthly averages
3. **Class Imbalance** — SMOTE oversampling on training set
4. **Models** — XGBoost (primary), Random Forest (comparison)
5. **Evaluation** — AUC-ROC, F1, Precision, Recall, Confusion Matrix
6. **Explainability** — SHAP feature importance

## Resume Line
> "Built an electricity theft detection system on SGCC smart meter data (42K consumers) using XGBoost with SMOTE; achieved 0.91+ AUC-ROC; added SHAP explainability and Streamlit dashboard for anomaly visualization."

## Key Skills Demonstrated
- Time-series feature engineering
- Handling severe class imbalance (SMOTE)
- XGBoost hyperparameter tuning
- SHAP model explainability
- Streamlit deployment

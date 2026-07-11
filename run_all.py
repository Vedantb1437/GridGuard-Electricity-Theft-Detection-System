"""
run_all.py — Run the complete pipeline in one command.
Usage: python run_all.py
"""

import subprocess
import sys
import os

def run(script, label):
    print(f"\n{'='*60}")
    print(f"  RUNNING: {label}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable, script], capture_output=False)
    if result.returncode != 0:
        print(f"\nERROR in {label}. Stopping.")
        sys.exit(1)

# Check data exists
data_path = os.path.join('data', 'data.csv')
if not os.path.exists(data_path):
    print(f"\nERROR: data/data.csv not found.")
    print("Please copy your data.csv into the data/ folder and re-run.")
    sys.exit(1)

run(os.path.join('src', 'preprocess.py'), 'Preprocessing + Feature Engineering')
run(os.path.join('src', 'train.py'),      'Model Training (XGBoost + RF + SMOTE)')
run(os.path.join('src', 'evaluate.py'),   'Evaluation + SHAP Plots')

print(f"\n{'='*60}")
print("  ALL STEPS COMPLETE!")
print(f"{'='*60}")
print("\nNext steps:")
print("  1. View plots in outputs/")
print("  2. Launch dashboard: streamlit run app/app.py")
print("  3. Predict new data: python src/predict.py --demo")

import pandas as pd
import numpy as np
import sklearn
import xgboost as xgb
import shap
import mlflow
import matplotlib
import seaborn as sns
import imblearn

print(f"Pandas: {pd.__version__}")
print(f"NumPy: {np.__version__}")
print(f"Scikit-learn: {sklearn.__version__}")
print(f"XGBoost: {xgb.__version__}")
print(f"SHAP: {shap.__version__}")
print(f"MLflow: {mlflow.__version__}")
print(f"Matplotlib: {matplotlib.__version__}")
print(f"Seaborn: {sns.__version__}")
print(f"Imbalanced-learn: {imblearn.__version__}")

print("\n All libraries loaded successfully!")
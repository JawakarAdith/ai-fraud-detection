markdown# 🔍 AI Fraud Detection System

An end-to-end machine learning project that detects
fraudulent credit card transactions using real world
banking data.

---

## 📌 Problem Statement

Credit card fraud costs banks billions every year.
Traditional rule based systems miss complex fraud patterns.
This project uses machine learning to automatically detect
fraud in real time with high accuracy.

---

## 📊 Dataset

- Source: Kaggle — Credit Card Fraud Detection
- Link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Size: 284,807 transactions
- Fraud cases: 492 (0.17% of total)
- Features: 30 columns (V1-V28 from PCA, Amount, Class)

> Dataset not included due to size (143MB)
> Download from Kaggle and place inside data/ folder

---

## 🧠 What This Project Does

1. Explores and understands the dataset
2. Handles severe class imbalance using SMOTE
3. Trains and compares two ML models
4. Explains predictions using SHAP
5. Tracks experiments using MLflow
6. Serves predictions via Streamlit app

---

## 🏆 Results

| Model | Precision | Recall | F1 Score | ROC-AUC | False Alarms |
|---|---|---|---|---|---|
| Logistic Regression | 0.06 | 0.92 | 0.11 | 0.97 | 1,509 |
| XGBoost | 0.69 | 0.87 | 0.77 | 0.9753 | 39 |

**Winner: XGBoost**
- 38x fewer false alarms (1,509 → 39)
- Precision jumped from 6% to 69%
- F1 Score jumped from 0.11 to 0.77
- Still catches 87% of real fraud

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python | Core language |
| Pandas | Data loading and manipulation |
| Scikit-learn | Splitting, scaling, Logistic Regression, metrics |
| XGBoost | Primary fraud detection model |
| Imbalanced-learn | SMOTE for handling class imbalance |
| SHAP | Model explainability |
| MLflow | Experiment tracking |
| Streamlit | Web application |
| Matplotlib/Seaborn | Visualizations |

---

## 📁 Project Structure
ai-fraud-detection/
├── data/
│   └── creditcard.csv        # Download from Kaggle
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_visualizations.ipynb
│   └── 03_model_training.ipynb
├── src/
│   └── app.py                # Streamlit app
├── models/
│   └── xgb_fraud_model.json  # Saved XGBoost model
├── requirements.txt
└── README.md

---

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/JawakarAdith/ai-fraud-detection.git
cd ai-fraud-detection
```

**2. Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install libraries**
```bash
pip install -r requirements.txt
```

**4. Download dataset**
Go to: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
Download creditcard.csv
Place it inside data/ folder

**5. Run notebooks in order**
01_data_exploration.ipynb
02_visualizations.ipynb
03_model_training.ipynb

**6. Run Streamlit app**
```bash
cd src
streamlit run app.py
```

---

## 💡 Key Concepts Learned

**Class Imbalance:**
492 fraud vs 284,315 legitimate
Model would ignore fraud without fixing this
SMOTE creates synthetic fraud examples to balance

**Why XGBoost over Logistic Regression:**
Logistic Regression draws one straight line
XGBoost builds 100 decision trees
Complex fraud patterns need complex model

**Precision vs Recall trade off:**
High Recall   = catches more fraud
High Precision = fewer false alarms
F1 Score      = balance of both

**SHAP Explainability:**
Opens the black box
Shows why each transaction was flagged
V14 is the strongest fraud signal

---

## 📈 Key Findings
✅ V14 is the strongest fraud signal
✅ Fraud transactions cluster at negative V14 values
✅ Amount has very low correlation with fraud
✅ SMOTE improved model learning significantly
✅ XGBoost reduced false alarms by 97%

---

## ⚠️ Limitations
Dataset columns are anonymized (V1-V28)
Cannot build real world input form
Real bank would have PCA pipeline to generate these
This is a research/learning project
Not a production ready system

---

## 👨‍💻 Author

**Jawakar Adith**
- GitHub: github.com/JawakarAdith

---

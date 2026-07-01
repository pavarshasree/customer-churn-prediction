# Customer Churn Prediction

A machine learning project that predicts whether a customer will churn (leave a subscription-based service) based on account, billing, and usage attributes.

## Overview

This project walks through a full classification workflow:

1. **Data generation** — a realistic synthetic telecom-style customer dataset (2,000 customers) with built-in relationships between features (tenure, contract type, support calls, etc.) and churn — modeled after the well-known "Telco Customer Churn" style of dataset.
2. **Preprocessing** — encoding categorical variables and scaling numeric features.
3. **Modeling** — trains and compares two classifiers:
   - Logistic Regression (baseline, interpretable)
   - Random Forest Classifier (captures non-linear relationships)
4. **Evaluation** — accuracy, precision/recall/F1, confusion matrix, ROC curve & AUC.
5. **Interpretation** — feature importance to identify the key drivers of churn.

> **Note:** A synthetic dataset is used here since this environment has no internet access to download a public dataset. The generator (`generate_synthetic_data()`) embeds realistic churn drivers (e.g. month-to-month contracts, high monthly charges, frequent support calls, and lack of tech support all increase churn risk) so the model learns genuine, interpretable patterns. To use a real dataset instead, replace this function with `pd.read_csv("your_real_data.csv")` — the rest of the pipeline works unchanged as long as column names line up.

## Results

- **Logistic Regression Accuracy:** 70.25%
- **Random Forest Accuracy:** 68.25%
- **ROC-AUC (Random Forest):** 0.733

| Output | File |
|---|---|
| Churn class distribution | `churn_distribution.png` |
| Confusion matrix | `confusion_matrix.png` |
| ROC curve | `roc_curve.png` |
| Feature importance | `feature_importance.png` |
| Generated dataset | `synthetic_customer_data.csv` |

## Key churn drivers identified by the model

Based on the Random Forest feature importance analysis, the strongest predictors of churn were tenure length, contract type (month-to-month contracts churn far more than annual ones), monthly charges, and number of customer support calls — all consistent with common real-world churn patterns.

## Tech stack

- Python
- pandas / NumPy (data generation & manipulation)
- scikit-learn (`LogisticRegression`, `RandomForestClassifier`, preprocessing & metrics)
- Matplotlib

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib
python churn_prediction.py
```

## Extending this project

- Swap in a real-world dataset (e.g. the IBM Telco Customer Churn dataset from Kaggle).
- Try gradient-boosted models (XGBoost, LightGBM) for a further accuracy boost.
- Add hyperparameter tuning (`GridSearchCV`) to optimize the Random Forest.
- Address class imbalance with SMOTE or class-weighting if churn is rare in a real dataset.
- Build a simple Streamlit/Flask dashboard for business users to explore churn risk by customer segment.

## Author

Pavarsha Sree

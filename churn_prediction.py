"""
Customer Churn Prediction
==========================
Predicts whether a customer will leave (churn) a subscription-based service
based on account and usage attributes, using a classification model.

Since no external dataset is bundled here, this script generates a
realistic synthetic telecom-style customer dataset with clear underlying
patterns (so the model has genuine signal to learn from), then trains
and evaluates a classifier on it. Swap `generate_synthetic_data()` for
`pd.read_csv("your_real_data.csv")` to use a real dataset (e.g. the
popular "Telco Customer Churn" dataset) instead.

Author: (your name here)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)


RANDOM_STATE = 42


def generate_synthetic_data(n_customers=2000, seed=RANDOM_STATE):
    """
    Generate a realistic synthetic customer dataset with believable
    relationships between features and churn (so classifiers have
    genuine signal to learn, not just noise).
    """
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(0, 72, n_customers)
    monthly_charges = np.round(rng.normal(70, 30, n_customers).clip(20, 150), 2)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers,
        p=[0.55, 0.25, 0.20],
    )
    tech_support = rng.choice(["Yes", "No"], size=n_customers, p=[0.4, 0.6])
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_customers, p=[0.35, 0.45, 0.20]
    )
    num_support_calls = rng.poisson(2, n_customers)
    payment_method = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        size=n_customers,
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_customers, p=[0.6, 0.4])
    senior_citizen = rng.choice([0, 1], size=n_customers, p=[0.85, 0.15])
    total_charges = np.round(monthly_charges * tenure_months + rng.normal(0, 50, n_customers), 2)
    total_charges = total_charges.clip(0)

    # Build churn probability from a logistic combination of realistic drivers:
    # - short tenure, month-to-month contracts, high charges, many support calls,
    #   and no tech support all increase churn risk.
    logit = (
        -1.5
        + 0.035 * (24 - tenure_months)
        + 0.9 * (contract_type == "Month-to-month")
        + 0.02 * (monthly_charges - 70)
        + 0.25 * num_support_calls
        + 0.5 * (tech_support == "No")
        + 0.3 * (internet_service == "Fiber optic")
        + 0.2 * (payment_method == "Electronic check")
        + 0.15 * senior_citizen
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, churn_prob)

    df = pd.DataFrame(
        {
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "contract_type": contract_type,
            "tech_support": tech_support,
            "internet_service": internet_service,
            "num_support_calls": num_support_calls,
            "payment_method": payment_method,
            "paperless_billing": paperless_billing,
            "senior_citizen": senior_citizen,
            "churn": churn,
        }
    )
    return df


def preprocess(df):
    """Encode categorical variables and split features/target."""
    df = df.copy()
    label_encoders = {}
    categorical_cols = [
        "contract_type",
        "tech_support",
        "internet_service",
        "payment_method",
        "paperless_billing",
    ]
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    X = df.drop(columns=["churn"])
    y = df["churn"]
    return X, y, label_encoders


def plot_churn_distribution(df, save_path="churn_distribution.png"):
    counts = df["churn"].value_counts().sort_index()
    labels = ["Stayed", "Churned"]
    plt.figure(figsize=(5, 4))
    plt.bar(labels, counts.values, color=["#4C72B0", "#DD8452"])
    plt.title("Customer Churn Distribution")
    plt.ylabel("Number of customers")
    for i, v in enumerate(counts.values):
        plt.text(i, v + 5, str(v), ha="center")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved churn distribution plot to {save_path}")


def plot_feature_importance(model, feature_names, save_path="feature_importance.png"):
    importances = model.feature_importances_
    order = np.argsort(importances)[::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(
        [feature_names[i] for i in order][::-1],
        importances[order][::-1],
        color="#55A868",
    )
    plt.title("Feature Importance - Churn Prediction (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved feature importance plot to {save_path}")


def plot_confusion_matrix(y_test, y_pred, save_path="confusion_matrix.png"):
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stayed", "Churned"])
    disp.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix - Churn Prediction")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix to {save_path}")


def plot_roc_curve(y_test, y_proba, save_path="roc_curve.png"):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.3f})", color="#C44E52")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Churn Prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved ROC curve to {save_path}")
    return auc


def main():
    print("Generating synthetic customer dataset...")
    df = generate_synthetic_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Churn rate: {df['churn'].mean() * 100:.1f}%\n")
    df.to_csv("synthetic_customer_data.csv", index=False)
    print("Saved dataset to synthetic_customer_data.csv")

    plot_churn_distribution(df)

    X, y, encoders = preprocess(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\nTraining Logistic Regression (baseline)...")
    log_reg = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    log_reg.fit(X_train_scaled, y_train)
    log_acc = accuracy_score(y_test, log_reg.predict(X_test_scaled))
    print(f"Logistic Regression Accuracy: {log_acc * 100:.2f}%")

    print("\nTraining Random Forest Classifier...")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=RANDOM_STATE
    )
    rf.fit(X_train, y_train)  # tree models don't need scaling
    y_pred = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)[:, 1]

    rf_acc = accuracy_score(y_test, y_pred)
    print(f"Random Forest Accuracy: {rf_acc * 100:.2f}%\n")

    print("Classification Report (Random Forest):")
    print(classification_report(y_test, y_pred, target_names=["Stayed", "Churned"]))

    plot_confusion_matrix(y_test, y_pred)
    auc = plot_roc_curve(y_test, y_proba)
    plot_feature_importance(rf, X.columns.tolist())

    print(f"ROC-AUC Score: {auc:.3f}")
    print("\nDone. All plots and the dataset have been saved to the current directory.")


if __name__ == "__main__":
    main()

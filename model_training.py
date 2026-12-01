import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

DATASET_URL = "https://raw.githubusercontent.com/npradaschnor/Pima-Indians-Diabetes-Dataset/master/diabetes.csv"

def main():
    # 1. Load dataset (local file if present, otherwise fetch from GitHub)
    if os.path.exists("diabetes.csv"):
        data = pd.read_csv("diabetes.csv")
        print("Loaded local diabetes.csv")
    else:
        data = pd.read_csv(DATASET_URL)
        print("Loaded Pima Indians Diabetes dataset from GitHub")

    # 2. Replace biologically impossible 0s with NaN, then impute with median
    columns_to_fix = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    data[columns_to_fix] = data[columns_to_fix].replace(0, np.nan)
    data[columns_to_fix] = data[columns_to_fix].fillna(data.median())

    # 3. Split features and target
    X = data.drop("Outcome", axis=1)
    y = data["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # 4. Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Train models
    models = {
        "Logistic Regression": LogisticRegression(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42),
    }

    print("\n--- Model Comparison (AUROC & Accuracy) ---")
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        probs = model.predict_proba(X_test_scaled)[:, 1]
        preds = model.predict(X_test_scaled)
        print(f"{name:20s} | AUROC: {roc_auc_score(y_test, probs):.3f} | Accuracy: {accuracy_score(y_test, preds):.3f}")

    # 6. Evaluate and save the Random Forest model & scaler
    rf_model = models["Random Forest"]
    rf_preds = rf_model.predict(X_test_scaled)
    print("\n--- Random Forest Classification Report ---")
    print(classification_report(y_test, rf_preds))

    joblib.dump(rf_model, "diabetes_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("Saved diabetes_model.pkl and scaler.pkl successfully!")

if __name__ == "__main__":
    main()

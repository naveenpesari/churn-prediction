"""
churn_prediction.py
Predicts whether a telecom customer will churn (leave) or stay,
using their account details and service usage.

Workflow: Load -> Clean -> Encode -> Split -> Train (2 models) -> Evaluate -> Feature Importance
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

# ---------- STEP 1: LOAD DATA ----------
url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
df = pd.read_csv(url)
print("Step 1: Data loaded. Shape:", df.shape)

# ---------- STEP 2: CLEAN DATA ----------
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
df.drop('customerID', axis=1, inplace=True)
print("Step 2: Data cleaned. Missing values now:", df.isnull().sum().sum())

# ---------- STEP 3: ENCODE CATEGORICAL COLUMNS ----------
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df_encoded = pd.get_dummies(df, drop_first=True)
print("Step 3: Data encoded. New shape:", df_encoded.shape)

# ---------- STEP 4: SPLIT DATA ----------
X = df_encoded.drop('Churn', axis=1)
y = df_encoded['Churn']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Step 4: Split done. Train: {X_train.shape[0]} rows, Test: {X_test.shape[0]} rows")
print(f"Churn rate in data: {y.mean()*100:.1f}% (this is why we need class_weight='balanced')")

# ---------- STEP 5: TRAIN MODELS ----------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(max_iter=1000, class_weight='balanced')
log_model.fit(X_train_scaled, y_train)

rf_model = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42)
rf_model.fit(X_train, y_train)
print("Step 5: Both models trained.")

# ---------- STEP 6: EVALUATE ----------
def evaluate(name, model, X_eval):
    preds = model.predict(X_eval)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    print(f"\n--- {name} ---")
    print(f"Accuracy: {acc:.3f}")
    print(f"F1-score: {f1:.3f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, preds))
    print("Classification Report:\n", classification_report(y_test, preds))
    return acc, f1

log_acc, log_f1 = evaluate("Logistic Regression", log_model, X_test_scaled)
rf_acc, rf_f1 = evaluate("Random Forest", rf_model, X_test)

# ---------- STEP 7: FEATURE IMPORTANCE ----------
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)
print("\nStep 7: Top 10 factors driving churn (Random Forest):")
print(top_features)

# ---------- SUMMARY ----------
print("\n========== SUMMARY ==========")
print(f"Logistic Regression -> Accuracy: {log_acc:.3f}, F1: {log_f1:.3f}")
print(f"Random Forest        -> Accuracy: {rf_acc:.3f}, F1: {rf_f1:.3f}")
best = "Random Forest" if rf_f1 > log_f1 else "Logistic Regression"
print(f"Best model: {best}")
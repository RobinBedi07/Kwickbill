import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

DATA_PATH = "data/train_invoices.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

NUMERIC = [
    "quantity", "unit_price", "discount_percent", "tax_percent",
    "shipping_cost", "total_amount", "invoice_month",
    "invoice_dayofweek", "payment_terms_days"
]
CATEGORICAL = [
    "customer_country", "product_category", "currency",
    "payment_method", "order_channel"
]
FEATURES = NUMERIC + CATEGORICAL
REQUIRED = FEATURES + ["invoice_date", "due_date", "is_overdue"]

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"{DATA_PATH} not found. Download train_invoices.csv from the Kaggle dataset "
        "used in the notebook and place it in the data/ folder."
    )

print("Loading invoice dataset...")
df = pd.read_csv(DATA_PATH)
missing = [c for c in REQUIRED if c not in df.columns]
if missing:
    raise ValueError(f"Dataset is missing required columns: {missing}")

df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
df["due_date"] = pd.to_datetime(df["due_date"], errors="coerce")
df["invoice_month"] = df["invoice_date"].dt.month
df["invoice_dayofweek"] = df["invoice_date"].dt.dayofweek
df["payment_terms_days"] = (df["due_date"] - df["invoice_date"]).dt.days
df["is_overdue"] = pd.to_numeric(df["is_overdue"], errors="coerce")
df = df.dropna(subset=FEATURES + ["is_overdue"])
df["is_overdue"] = df["is_overdue"].astype(int)
df = df[df["is_overdue"].isin([0, 1])]

# Keep a chronological validation split where possible.
years = df["invoice_date"].dt.year
if (years == 2023).any() and (years < 2023).any():
    train_df = df[years < 2023].copy()
    val_df = df[years == 2023].copy()
else:
    train_df, val_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["is_overdue"]
    )

# Sampling keeps training feasible on a typical student laptop.
train_df = train_df.sample(n=min(200_000, len(train_df)), random_state=42)
val_df = val_df.sample(n=min(50_000, len(val_df)), random_state=42)

X_train, y_train = train_df[FEATURES], train_df["is_overdue"]
X_val, y_val = val_df[FEATURES], val_df["is_overdue"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
])
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=500, random_state=42))
])

print(f"Training on {len(X_train):,} invoices; validating on {len(X_val):,}...")
model.fit(X_train, y_train)
prob = model.predict_proba(X_val)[:, 1]

# Select a threshold for F1 on validation only; never tune on final test data.
thresholds = np.arange(0.05, 0.401, 0.01)
best_threshold = max(
    thresholds,
    key=lambda t: f1_score(y_val, (prob >= t).astype(int), zero_division=0)
)
pred = (prob >= best_threshold).astype(int)

metrics = {
    "Accuracy": float(accuracy_score(y_val, pred)),
    "Precision": float(precision_score(y_val, pred, zero_division=0)),
    "Recall": float(recall_score(y_val, pred, zero_division=0)),
    "F1": float(f1_score(y_val, pred, zero_division=0)),
    "ROC-AUC": float(roc_auc_score(y_val, prob)),
    "PR-AUC": float(average_precision_score(y_val, prob))
}
bundle = {
    "model": model,
    "threshold": float(best_threshold),
    "metrics": metrics,
    "features": FEATURES,
    "algorithm": "Logistic Regression"
}
joblib.dump(bundle, os.path.join(MODEL_DIR, "invoice_risk_model.joblib"))
print("\nValidation metrics:")
for key, value in metrics.items():
    print(f"{key}: {value:.4f}")
print(f"\nSelected threshold: {best_threshold:.2f}")
print("Saved model to models/invoice_risk_model.joblib")
print("Training complete. Now run: streamlit run app.py")

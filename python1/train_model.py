"""
Train Logistic Regression AND Random Forest classifiers to predict startup success.
Saves model.pkl, model_assets.pkl, and model_results.pkl for use in the Streamlit app.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, accuracy_score,
                              confusion_matrix, roc_auc_score, roc_curve,
                              precision_score, recall_score, f1_score)
import joblib
import warnings
warnings.filterwarnings("ignore")

# ─── Load Data ───────────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv("investments_VC.csv", encoding="latin-1", low_memory=False)
df.columns = [c.strip() for c in df.columns]

# Clean funding
df["funding_total_usd"] = pd.to_numeric(
    df["funding_total_usd"].astype(str).str.strip().str.strip('"').str.replace(',', '').str.replace(' ', ''),
    errors='coerce'
).fillna(0)

# Clean text columns
for col in ["status", "country_code", "state_code", "market", "region", "city"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()

df["founded_year"] = pd.to_numeric(df["founded_year"], errors="coerce")
df["funding_rounds"] = pd.to_numeric(df["funding_rounds"], errors="coerce").fillna(0)

# ─── Target: acquired = Success (1), closed = Fail (0) ──────────────────────
model_df = df[df["status"].isin(["acquired", "closed"])].copy()
model_df["target"] = (model_df["status"] == "acquired").astype(int)

print(f"Dataset size: {len(model_df):,} companies")
print(f"  Acquired (Success): {model_df['target'].sum():,}")
print(f"  Closed (Fail):      {(model_df['target'] == 0).sum():,}")

# ─── Feature Engineering ────────────────────────────────────────────────────
le_market = LabelEncoder()
le_country = LabelEncoder()
le_state = LabelEncoder()

top_markets = model_df["market"].value_counts().head(50).index.tolist()
top_countries = model_df["country_code"].value_counts().head(30).index.tolist()
top_states = model_df["state_code"].value_counts().head(40).index.tolist() if "state_code" in model_df.columns else []

model_df["market_clean"] = model_df["market"].apply(lambda x: x if x in top_markets else "Other")
model_df["country_clean"] = model_df["country_code"].apply(lambda x: x if x in top_countries else "Other")
if "state_code" in model_df.columns:
    model_df["state_clean"] = model_df["state_code"].apply(lambda x: x if x in top_states else "Other")
else:
    model_df["state_clean"] = "Other"
    top_states = ["Other"]

le_market.fit(model_df["market_clean"].unique())
le_country.fit(model_df["country_clean"].unique())
le_state.fit(model_df["state_clean"].unique())

model_df["market_encoded"] = le_market.transform(model_df["market_clean"])
model_df["country_encoded"] = le_country.transform(model_df["country_clean"])
model_df["state_encoded"] = le_state.transform(model_df["state_clean"])

# Funding type flags
funding_round_cols = ["seed", "venture", "angel", "round_A", "round_B"]
for col in funding_round_cols:
    if col in model_df.columns:
        model_df[col] = pd.to_numeric(
            model_df[col].astype(str).str.strip().str.strip('"').str.replace(',', '').str.replace(' ', ''),
            errors='coerce'
        ).fillna(0)

model_df["has_seed"] = (model_df.get("seed", pd.Series([0]*len(model_df))) > 0).astype(int)
model_df["has_venture"] = (model_df.get("venture", pd.Series([0]*len(model_df))) > 0).astype(int)
model_df["has_angel"] = (model_df.get("angel", pd.Series([0]*len(model_df))) > 0).astype(int)
model_df["has_round_a"] = (model_df.get("round_A", pd.Series([0]*len(model_df))) > 0).astype(int)
model_df["has_round_b"] = (model_df.get("round_B", pd.Series([0]*len(model_df))) > 0).astype(int)

model_df["founded_year"] = model_df["founded_year"].fillna(model_df["founded_year"].median())

# ─── Feature Columns ────────────────────────────────────────────────────────
feature_cols = [
    "funding_total_usd", "funding_rounds", "founded_year",
    "market_encoded", "country_encoded", "state_encoded",
    "has_seed", "has_venture", "has_angel", "has_round_a", "has_round_b",
]

X = model_df[feature_cols].values
y = model_df["target"].values

# ─── Correlation Heatmap Data ────────────────────────────────────────────────
print("\nComputing correlation matrix for heatmap...")
heatmap_df = model_df[feature_cols + ["target"]].copy()
corr_matrix = heatmap_df.corr().round(3)
print("Correlation matrix computed.")

# ─── Train/Test Split ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining set: {len(X_train):,} | Test set: {len(X_test):,}")

# ─── Scale for Logistic Regression ──────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ─── Train Model 1: Logistic Regression ─────────────────────────────────────
print("\nTraining Logistic Regression...")
lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
    C=1.0,
)
lr_model.fit(X_train_scaled, y_train)

lr_pred = lr_model.predict(X_test_scaled)
lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]
lr_acc = accuracy_score(y_test, lr_pred)
lr_prec = precision_score(y_test, lr_pred)
lr_rec = recall_score(y_test, lr_pred)
lr_f1 = f1_score(y_test, lr_pred)
lr_auc = roc_auc_score(y_test, lr_proba)
lr_cm = confusion_matrix(y_test, lr_pred).tolist()
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_proba)

print(f"  Accuracy:  {lr_acc:.4f}")
print(f"  Precision: {lr_prec:.4f}")
print(f"  Recall:    {lr_rec:.4f}")
print(f"  F1-Score:  {lr_f1:.4f}")
print(f"  ROC-AUC:   {lr_auc:.4f}")

# ─── Train Model 2: Random Forest ───────────────────────────────────────────
print("\nTraining Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_proba = rf_model.predict_proba(X_test)[:, 1]
rf_acc = accuracy_score(y_test, rf_pred)
rf_prec = precision_score(y_test, rf_pred)
rf_rec = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_proba)
rf_cm = confusion_matrix(y_test, rf_pred).tolist()
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_proba)

print(f"  Accuracy:  {rf_acc:.4f}")
print(f"  Precision: {rf_prec:.4f}")
print(f"  Recall:    {rf_rec:.4f}")
print(f"  F1-Score:  {rf_f1:.4f}")
print(f"  ROC-AUC:   {rf_auc:.4f}")

# ─── Declare Best Model ──────────────────────────────────────────────────────
best_model_name = "Random Forest" if rf_f1 >= lr_f1 else "Logistic Regression"
best_model = rf_model if rf_f1 >= lr_f1 else lr_model
print(f"\nBest Model: {best_model_name}")

# ─── Feature Importance (RF) ────────────────────────────────────────────────
feature_importance = dict(zip(feature_cols, rf_model.feature_importances_))
print("\nFeature Importances (Random Forest):")
for name, imp in sorted(feature_importance.items(), key=lambda x: -x[1]):
    print(f"  {name:25s} {imp:.4f}")

# ─── Save Model & Assets ────────────────────────────────────────────────────
# Save the best model as model.pkl (used by predictor)
joblib.dump(rf_model, "model.pkl")
print("\nSaved model.pkl (Random Forest - used for predictions)")

assets = {
    "le_market": le_market,
    "le_country": le_country,
    "le_state": le_state,
    "scaler": scaler,
    "top_markets": top_markets,
    "top_countries": top_countries,
    "top_states": top_states,
    "feature_cols": feature_cols,
}
joblib.dump(assets, "model_assets.pkl")
print("Saved model_assets.pkl")

# Save all results for display in the app
results = {
    # Logistic Regression
    "lr_acc": lr_acc, "lr_prec": lr_prec, "lr_rec": lr_rec,
    "lr_f1": lr_f1, "lr_auc": lr_auc, "lr_cm": lr_cm,
    "lr_fpr": lr_fpr.tolist(), "lr_tpr": lr_tpr.tolist(),

    # Random Forest
    "rf_acc": rf_acc, "rf_prec": rf_prec, "rf_rec": rf_rec,
    "rf_f1": rf_f1, "rf_auc": rf_auc, "rf_cm": rf_cm,
    "rf_fpr": rf_fpr.tolist(), "rf_tpr": rf_tpr.tolist(),

    # Feature importance & heatmap
    "feature_importance": feature_importance,
    "feature_cols": feature_cols,
    "corr_matrix": corr_matrix.to_dict(),
    "corr_columns": list(corr_matrix.columns),

    # Best model info
    "best_model_name": best_model_name,
}
joblib.dump(results, "model_results.pkl")
print("Saved model_results.pkl")
print("\nTraining complete! All files ready for deployment.")
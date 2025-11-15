import numpy as np
import pandas as pd
import urllib.request
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import joblib

# -----------------------------
# Load dataset (download if not available)
# -----------------------------
try:
    data = pd.read_csv("german_credit_data.csv", header=None)
except:
    print("Downloading dataset...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/credit-screening/crx.data"
    urllib.request.urlretrieve(url, "german_credit_data.csv")
    data = pd.read_csv("german_credit_data.csv", header=None)

# -----------------------------
# Data preprocessing
# -----------------------------
data = data.replace('?', np.nan)
data = data.dropna()  # Remove rows with missing values

# Separate features and target BEFORE encoding
X_raw = data.iloc[:, :-1]
y_raw = data.iloc[:, -1]

# Correct target mapping for UCI credit dataset (+ = good, - = bad)
y = np.where(y_raw == '+', 1, 0)

# One-hot encode features only
X = pd.get_dummies(X_raw, drop_first=True).values

# Check class distribution
print("Class distribution:", np.unique(y, return_counts=True))

# -----------------------------
# Train-test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# -----------------------------
# Define models
# -----------------------------
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42))
    ]),
    "Decision Tree": DecisionTreeClassifier(max_depth=7, min_samples_split=5, random_state=42),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=9))
    ]),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42)
}

# -----------------------------
# Train and evaluate models
# -----------------------------
results = {}
plt.figure(figsize=(8, 6))

print("\nEvaluating models...")
for name, model in models.items():
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    acc = accuracy_score(y_test, model.predict(X_test))
    results[name] = auc
    print(f"{name}: Accuracy = {acc:.4f}, ROC-AUC = {auc:.4f}")

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_test, proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")

# -----------------------------
# Find best model
# -----------------------------
best_model_name = max(results, key=results.get)
best_auc = results[best_model_name]
print(f"\n✅ Best Model: {best_model_name} with AUC = {best_auc:.4f}")

# -----------------------------
# Save best model
# -----------------------------
best_model = models[best_model_name]
joblib.dump(best_model, "best_model.pkl")
print("Best model saved as best_model.pkl")

# -----------------------------
# Plot ROC curves
# -----------------------------
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves for All Models")
plt.legend()
plt.show()

if best_auc > 0.79:
    print("🎯 SUCCESS! AUC > 0.79 — Ready for submission!")
else:
    print("⚠️ AUC < 0.79 — Try tuning hyperparameters for RandomForest/GBM")
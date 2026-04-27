
# LOGISTIC REGRESSION - FINAL FULL VERSION

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc

# ==============================
# STEP 1: Create Output Folder
# ==============================
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

# ==============================
# STEP 2: Load Dataset
# ==============================
df = pd.read_csv('data/heart_disease_data.csv')

print("Dataset Shape:", df.shape)

# ==============================
# STEP 3: Split Data
# ==============================
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# STEP 4: Scaling
# ==============================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==============================
# STEP 5: Logistic Regression + Tuning
# ==============================
params = {'C': [0.01, 0.1, 1, 10]}

grid = GridSearchCV(LogisticRegression(max_iter=1000), params, cv=5)
grid.fit(X_train, y_train)

model = grid.best_estimator_
print("Best Parameters:", grid.best_params_)

# ==============================
# STEP 6: Predictions
# ==============================
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ==============================
# STEP 7: Evaluation
# ==============================
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ==============================
# STEP 8: Confusion Matrix Plot
# ==============================
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
plt.show()

# ==============================
# STEP 9: ROC Curve
# ==============================
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig(os.path.join(output_dir, "roc_curve.png"))
plt.show()

print("AUC Score:", roc_auc)

# ==============================
# STEP 10: Feature Importance Plot
# ==============================
coefficients = pd.DataFrame(model.coef_[0], X.columns, columns=['Coefficient'])
coefficients = coefficients.sort_values(by='Coefficient', ascending=False)

plt.figure(figsize=(8,6))
sns.barplot(x=coefficients['Coefficient'], y=coefficients.index)
plt.title("Feature Importance (Logistic Regression)")
plt.savefig(os.path.join(output_dir, "feature_importance.png"))
plt.show()

# ==============================
# STEP 11: Cross Validation
# ==============================
cv_score = cross_val_score(model, X_train, y_train, cv=5).mean()
print("Cross Validation Score:", cv_score)

# ==============================
# STEP 12: Save Results
# ==============================
with open(os.path.join(output_dir, "results.txt"), "w") as f:
    f.write(f"Accuracy: {accuracy}\n")
    f.write(f"AUC: {roc_auc}\n")
    f.write(f"Cross Validation: {cv_score}\n")

print("\n🔥 ALL OUTPUTS SAVED IN 'outputs' FOLDER 🔥")

# ==========================================
# Heart Disease Prediction using KNN
# ==========================================

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE

# ==========================================
# Step 1: Load Dataset
# ==========================================
data = pd.read_csv("heart.csv")

print("Dataset Shape:", data.shape)
print("\nFirst 5 rows:\n", data.head())

# ==========================================
# Step 2: Data Preprocessing
# ==========================================
# Drop unnecessary columns
data = data.drop(['id', 'dataset'], axis=1)

# Handle missing values
numerical_cols = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca']
categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']

# Impute numerical with mean
num_imputer = SimpleImputer(strategy='mean')
data[numerical_cols] = num_imputer.fit_transform(data[numerical_cols])

# Impute categorical with most_frequent
cat_imputer = SimpleImputer(strategy='most_frequent')
data[categorical_cols] = cat_imputer.fit_transform(data[categorical_cols])

# Encode categorical variables
le = LabelEncoder()
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])

print("\nAfter preprocessing:")
print(data.info())
print("\nChecking Missing Values after imputation:")
print(data.isnull().sum())

# ==========================================
# Step 3: Feature & Target Separation
# ==========================================
X = data.drop("num", axis=1)
y = data["num"]

# ==========================================
# Step 4: Train-Test Split
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================
# Step 4.5: Handle Class Imbalance with SMOTE
# ==========================================
# smote = SMOTE(random_state=42)
# X_train, y_train = smote.fit_resample(X_train, y_train)

# print(f"After SMOTE: X_train shape: {X_train.shape}, y_train distribution: {y_train.value_counts()}")

# ==========================================
# Step 5: Feature Scaling (IMPORTANT)
# ==========================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================================
# Step 6: KNN Model Training
# ==========================================
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# ==========================================
# Step 7: Prediction
# ==========================================
y_pred = knn.predict(X_test)

# ==========================================
# Step 8: Evaluation
# ==========================================
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig("confusion_matrix.png")
plt.close()

# ==========================================
# Step 9: Hyperparameter Tuning with Cross-Validation
# ==========================================
param_grid = {'n_neighbors': list(range(1, 21))}
knn = KNeighborsClassifier()
grid_knn = GridSearchCV(knn, param_grid, cv=5, scoring='accuracy')
grid_knn.fit(X_train, y_train)

best_k = grid_knn.best_params_['n_neighbors']
print(f"\nBest k value from CV: {best_k}")

knn_best = grid_knn.best_estimator_
y_pred_best = knn_best.predict(X_test)

accuracy_best = accuracy_score(y_test, y_pred_best)
print(f"Accuracy with best k ({best_k}): {accuracy_best}")

# Confusion Matrix for best k
cm_best = confusion_matrix(y_test, y_pred_best)
print(f"\nConfusion Matrix with best k ({best_k}):")
print(cm_best)

print("\nClassification Report with best k:")
print(classification_report(y_test, y_pred_best, zero_division=0))

# ==========================================
# Step 10: Try Random Forest for Comparison
# ==========================================
rf = RandomForestClassifier(random_state=42, class_weight='balanced')
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

accuracy_rf = accuracy_score(y_test, y_pred_rf)
print(f"\nRandom Forest Accuracy: {accuracy_rf}")

cm_rf = confusion_matrix(y_test, y_pred_rf)
print("\nRandom Forest Confusion Matrix:")
print(cm_rf)

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred_rf, zero_division=0))

# Tune RF
param_grid_rf = {'n_estimators': [100, 200, 300], 'max_depth': [None, 10, 20, 30]}
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), param_grid_rf, cv=5, scoring='accuracy')
grid_rf.fit(X_train, y_train)

best_rf = grid_rf.best_estimator_
y_pred_rf_tuned = best_rf.predict(X_test)

accuracy_rf_tuned = accuracy_score(y_test, y_pred_rf_tuned)
print(f"\nTuned Random Forest Accuracy: {accuracy_rf_tuned}")

cm_rf_tuned = confusion_matrix(y_test, y_pred_rf_tuned)
print("\nTuned Random Forest Confusion Matrix:")
print(cm_rf_tuned)

print("\nTuned Random Forest Classification Report:")
print(classification_report(y_test, y_pred_rf_tuned, zero_division=0))

# ==========================================
# Step 11: Try SVM for Comparison
# ==========================================
svm = SVC(random_state=42)
svm.fit(X_train, y_train)
y_pred_svm = svm.predict(X_test)

accuracy_svm = accuracy_score(y_test, y_pred_svm)
print(f"\nSVM Accuracy: {accuracy_svm}")

cm_svm = confusion_matrix(y_test, y_pred_svm)
print("\nSVM Confusion Matrix:")
print(cm_svm)

print("\nSVM Classification Report:")
print(classification_report(y_test, y_pred_svm, zero_division=0))
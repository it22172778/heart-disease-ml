# 🫀 Heart Disease Prediction using Machine Learning

## 📌 Project Overview
This project focuses on predicting heart disease using machine learning algorithms. The goal is to analyze patient medical data and classify whether a patient has heart disease.

We used a real-world dataset and applied multiple machine learning algorithms, including:
- K-Nearest Neighbors (KNN)
- Decision Tree
- Logistic Regression / Random Forest (based on implementation)

---

## 👥 Group Members
- Name 1 – email@example.com
- Name 2 – email@example.com
- Name 3 – email@example.com

---

## 📊 Dataset
We used the **Heart Disease Dataset** from Kaggle.

🔗 Dataset Link:  
https://www.kaggle.com/datasets/ronitf/heart-disease-uci

### 📌 Dataset Description
- Contains medical attributes such as age, sex, cholesterol, etc.
- Total records: ~920
- Target variable:
  - `0` → No heart disease
  - `1–4` → Different levels of heart disease

---

## ⚙️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

---

## 🔄 Data Preprocessing
The following preprocessing steps were performed:
- Removed unnecessary columns (`id`, `dataset`)
- Handled missing values:
  - Mean for numerical data
  - Most frequent for categorical data
- Encoded categorical variables using Label Encoding
- Applied feature scaling using StandardScaler
- Split dataset into training and testing sets (80/20)

---

## 🤖 Machine Learning Algorithms

### 1. K-Nearest Neighbors (KNN)
- Distance-based classification
- Used StandardScaler for normalization
- Hyperparameter tuning performed using GridSearchCV

### 2. Decision Tree
- Tree-based classification model
- Easy to interpret and visualize

### 3. Random Forest
- Ensemble method
- Provided better accuracy compared to KNN

---

## 📈 Results

| Algorithm        | Accuracy |
|----------------|---------|
| KNN (K=5)       | ~53%    |
| KNN (Best K=14) | ~52%    |
| Random Forest   | ~58%    |
| SVM             | ~54%    |

### 📊 Observations
- Random Forest performed best
- KNN performed moderately
- Model struggled with multi-class imbalance

---

## 📉 Limitations
- Class imbalance affects prediction
- KNN is sensitive to scaling
- Lower performance for minority classes

---

## 🚀 Future Improvements
- Apply SMOTE for class balancing
- Perform feature selection
- Use advanced models (e.g., Gradient Boosting)
- Improve hyperparameter tuning

---

## 📁 Project Structure

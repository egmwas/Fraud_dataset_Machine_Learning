# Fraud Detection: End-to-End Machine Learning Pipeline

## 📌 Project Overview
Fraud detection is a classic highly imbalanced classification problem, where correctly identifying fraudulent transactions is critical while minimizing false negatives.
This project builds a robust, leakage-aware, end-to-end machine learning pipeline to detect fraudulent transactions using real-world transaction data.

## 🎯 Objectives

- Clean and preprocess raw transaction data
- Handle missing values using statistically sound imputation
- Address severe class imbalance using SMOTE
- Train and evaluate multiple machine learning models
- Interpret model predictions using feature importance
- Evaluate models using ROC-AUC, a metric suitable for fraud problems

## 🧰 Tools & Technologies

- Python
- Pandas, NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- XGBoost
- Matplotlib
- GridSearchCV

## 🗂 Dataset

Source: Public fraud dataset

Target variable: isFraud

Highly imbalanced (fraud cases ≪ non-fraud cases)

## 🔍 Methodology
1. Data Preparation

- Train-test split with stratification
- Removal of features with >20% missingness
- Mean imputation for numerical variables
- Mode imputation for categorical variables

2. Feature Engineering

- One-hot encoding of categorical variables
- Feature alignment between train and test sets
- Standardization using StandardScaler

3. Class Imbalance Handling

- Applied SMOTE to oversample minority class
- Preserved test set integrity to avoid data leakage

4. Modeling

- Random Forest with class weighting
- XGBoost with scale_pos_weight tuning
- Hyperparameter tuning using GridSearchCV
- Evaluation using ROC-AUC and classification metrics

## 📊 Results

- Both Random Forest and XGBoost performed well on imbalanced data 
- XGBoost achieved strong ROC-AUC on the test set
- Feature importance analysis provided interpretability into fraud drivers

## 🧠 Key Learnings

- Accuracy is misleading for fraud detection — ROC-AUC is essential
- Proper handling of imbalance dramatically improves model performance
- Preventing data leakage is critical in real-world ML systems

## 🚀 Future Improvements

- Threshold optimization based on business cost
- SHAP-based explainability
- Deployment as an API (FastAPI)
- Real-time fraud scoring pipeline
------------
## 📎 Author

Edward Mwangi

Data Science | Machine Learning | Analytics

📍 Kenya

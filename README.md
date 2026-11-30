# 💳 CreditWise – Explainable Credit Risk Analyzer

An interactive Machine Learning application that analyzes historical financial data and predicts credit risk using classification algorithms.

## 📌 Project Overview

CreditWise is a machine learning-based credit risk analysis system developed as part of the CodeAlpha Machine Learning Internship.

It compares multiple classification algorithms and provides an interactive dashboard to explore model performance and estimate credit risk.

## 🎯 Objectives

- Analyze historical credit data.
- Predict Good or Bad credit risk.
- Compare different machine learning algorithms.
- Visualize model performance using evaluation metrics.
- Provide an interactive prediction dashboard.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 📂 Dataset

**UCI Statlog German Credit Data**

- 1,000 records
- 20 input features
- 700 Good credit records
- 300 Bad credit records

The dataset contains historical financial and personal attributes.

## 🤖 Machine Learning Algorithms

1. Logistic Regression
2. Decision Tree
3. Random Forest

## 📊 Model Evaluation Results

| Algorithm | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 70.50% | 50.94% | 45.00% | 47.79% | 75.94% |
| Decision Tree | 68.50% | 44.83% | 21.67% | 29.21% | 67.99% |
| Random Forest | 75.00% | 62.50% | 41.67% | 50.00% | 79.49% |

**Best model:** Random Forest, selected based on F1-score for the Bad credit class.

## ✨ Key Features

- Interactive Streamlit dashboard
- Dataset statistics and preview
- Model performance comparison
- Accuracy comparison visualization
- Precision, Recall and F1-score visualization
- Confusion matrix heatmap
- ROC curve
- Individual credit risk prediction
- Estimated Good and Bad risk probabilities

## 📁 Project Structure

```text
CodeAlpha_CreditScoring/
│
├── data/
│   └── german.data
│
├── models/
│   └── best_credit_model.joblib
│
├── src/
│   ├── preprocess.py
│   ├── train_model.py
│   └── visualize.py
│
├── outputs/
│   ├── model_comparison.csv
│   ├── confusion_matrix.csv
│   ├── accuracy_comparison.png
│   ├── performance_comparison.png
│   ├── confusion_matrix.png
│   └── roc_curve.png
│
├── app.py
└── README.md
```

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib
```

### 3. Run the Streamlit application

```bash
streamlit run src/app.py
```

## 🚀 Future Enhancements

- Explainable AI using SHAP
- Improved model fairness analysis
- Additional credit risk datasets
- Enhanced dashboard design
- Model deployment on a cloud platform

## ⚠️ Disclaimer

This project is developed for educational and internship purposes only. Predictions are model estimates based on historical data and must not be used as actual financial or loan approval decisions.

## 👩‍💻 Project Information

**Project:** CreditWise – Explainable Credit Risk Analyzer  
**Internship:** CodeAlpha – Machine Learning Internship  
**Task:** Task 1 – Credit Scoring Model

# 🎓 Student Performance Prediction

## Project Overview

An end-to-end machine learning project that predicts students' exam scores based on academic, behavioral, and environmental factors.

## 🚀 Live Demo

[[Open Streamlit App](https://kky262tm2zmhmknhjthvge.streamlit.app/)](https://kky262tm2zmhmknhjthvge.streamlit.app/)

## 📊 Project Stages

1. **Data Cleaning** — Missing values, duplicates, and outliers.
2. **EDA** — Visualizations, correlations, and insights.
3. **Feature Engineering** — Encoding, scaling, and new features.
4. **Model Development** — Training, tuning, and evaluation.
5. **Explainable AI** — SHAP explanations and Streamlit deployment.

## 📁 Project Structure

```text
Student-Performance-Prediction/
├── app.py
├── requirements.txt
├── Student_Performance_Reviewed.ipynb
├── models/
│   ├── final_model.joblib
│   └── final_model_info.json
└── README.md
```

## 🤖 Model Results

**Selected Model:** Huber Regression

| Metric | Result |
|--------|--------|
| MAE | 0.204 |
| RMSE | 1.516 |
| R² | 0.826 |

Results are provisional because the holdout was previously examined.

## 🛠️ Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SHAP
- Streamlit
- Google Colab

## 💻 Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📚 Dataset

[Student Performance Factors — Kaggle](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)

License: CC0

## 👥 Team Responsibilities

- Person 1 — Problem Definition & Data Cleaning
- Person 2 — Exploratory Data Analysis
- Person 3 — Preprocessing & Feature Engineering
- Person 4 — Model Development & Evaluation
- Person 5 — Explainable AI & Streamlit Deployment

## ⚠️ Limitations

Predictions are estimates. Independent validation is needed before using the model for real educational decisions.

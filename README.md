# 🎓 Student Performance Prediction

## Project Overview

An end-to-end machine learning project that predicts students' exam scores based on academic, behavioral, and environmental factors.

## 🚀 Live Demo

[Open Streamlit App](https://kky262tm2zmhmknhjthvge.streamlit.app/)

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
├── explanations.py
├── requirements.txt
├── Student_Performance_Reviewed.ipynb
├── Student_Performance_XAI.ipynb
├── models/
│   ├── final_model.joblib
│   ├── explanation_reference.json
│   └── final_model_info.json
└── README.md
```

## 🤖 Model Results

**Rounded Linear Regression** had the lowest mean absolute error (MAE) in five-fold cross-validation across 5,284 training rows. The [training notebook](Student_Performance_Reviewed.ipynb) compares three models on the same folds and tests whether rounding to whole exam points improves predictions.

| Model after rounding | Validation MAE (points) |
|---|---:|
| Linear Regression | 0.415 |
| KNN Regression (15 neighbors, Euclidean distance) | 1.443 |
| Decision Tree | 1.718 |

The model uses 19 original inputs. Enter the score from an earlier exam in the previous score field. The study-hours and attendance interaction and the tutoring flag were evaluated separately and excluded from the saved pipeline.

### Held-out results

The [saved evaluation](models/final_model_info.json) covers 1,322 test rows.

| Metric | Result |
|---|---:|
| MAE | 0.322 |
| RMSE | 1.546 |
| R² | 0.819 |

A few large errors raise RMSE more than MAE. The holdout was examined during earlier project work, so treat these estimates as provisional.

## Explainability

The app displays global mean absolute SHAP contributions and local signed contributions for each prediction. The linear interventional calculation uses the training split as its reference and groups encoded categories by original feature. Contributions explain the unrounded estimate and do not establish causation.

To reproduce the reference and example in Colab, open `Student_Performance_XAI.ipynb` and upload the original `StudentPerformanceFactors.csv`. When updating the model, use the three files from the same notebook_export/models run. The app checks the model hash before showing explanations. If explanations are unavailable, regenerate the reference with the matching model and original training data.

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

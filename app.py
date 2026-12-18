from pathlib import Path
import json
import hashlib
import joblib
import pandas as pd
import streamlit as st
from explanations import grouped_values

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "final_model.joblib"
INFO_PATH = BASE_DIR / "models" / "final_model_info.json"
REFERENCE_PATH = BASE_DIR / "models" / "explanation_reference.json"

st.set_page_config(page_title="Student Exam Score Predictor", page_icon="🎓", layout="wide")
st.title("Student Exam Score Prediction")
st.write("Enter a student's academic, behavioral, and environmental information.")

if not MODEL_PATH.exists() or not INFO_PATH.exists():
    st.error("Missing model files. Place final_model.joblib and final_model_info.json in a 'models' folder beside app.py.")
    st.stop()

@st.cache_resource
def load_assets():
    reference = None
    if REFERENCE_PATH.exists():
        candidate = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
        if candidate.get("model_sha256") == hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest():
            reference = candidate
    return joblib.load(MODEL_PATH), json.loads(INFO_PATH.read_text(encoding="utf-8")), reference

model, info, reference = load_assets()
pipeline = getattr(model, "regressor_", model)
preprocessor = pipeline.named_steps["preprocess"]
numeric_cols = list(preprocessor.transformers_[0][2])
categorical_cols = list(preprocessor.transformers_[1][2])
numeric_transformer = preprocessor.named_transformers_["numeric"]
categorical_transformer = preprocessor.named_transformers_["categorical"]
numeric_medians = numeric_transformer.named_steps["imputer"].statistics_
categorical_categories = categorical_transformer.named_steps["onehot"].categories_

with st.form("student_inputs"):
    st.subheader("Student information")
    values = {}
    left, right = st.columns(2)
    for i, col in enumerate(numeric_cols):
        default = float(numeric_medians[i])
        label = "Previous Exam Score (0–100)" if col == "Previous_Scores" else col.replace("_", " ")
        with (left if i % 2 == 0 else right):
            if col == "Attendance":
                value = st.number_input(label, min_value=0.0, max_value=100.0, value=min(100.0, max(0.0, default)), step=1.0)
            elif col in ("Sleep_Hours", "Physical_Activity"):
                value = st.number_input(label, min_value=0.0, max_value=24.0, value=min(24.0, max(0.0, default)), step=0.5)
            elif col == "Previous_Scores":
                value = st.number_input(label, min_value=0.0, max_value=100.0, value=min(100.0, max(0.0, default)), step=1.0)
            elif col == "Hours_Studied":
                value = st.number_input(label, min_value=0.0, max_value=168.0, value=min(168.0, max(0.0, default)), step=1.0)
            elif col == "Tutoring_Sessions":
                value = st.number_input(label, min_value=0.0, value=max(0.0, default), step=1.0)
            else:
                value = st.number_input(label, value=default)
            values[col] = value

    for i, col in enumerate(categorical_cols):
        with (left if i % 2 == 0 else right):
            values[col] = st.selectbox(col.replace("_", " "), list(categorical_categories[i]))

    submitted = st.form_submit_button("Predict exam score", type="primary")

if submitted:
    input_df = pd.DataFrame([values], columns=info["feature_columns"])
    prediction = float(model.predict(input_df)[0])
    st.success(f"Predicted exam score: {prediction:.0f} / 100")
    st.caption("This is a model estimate, not a guaranteed exam result.")
    with st.expander("Review submitted input"):
        st.dataframe(input_df, width="stretch")
    if reference:
        base, contributions = grouped_values(model, input_df, reference)
        local = contributions.iloc[0].sort_values(key=abs, ascending=False)
        st.subheader("Why this prediction?")
        st.caption(f"Reference score: {base:.2f}. Positive values raise the unrounded estimate; negative values lower it.")
        st.bar_chart(local.rename_axis("Feature").rename("Score contribution"))
        st.caption("Contributions explain the model estimate before rounding. They do not establish causation.")
    else:
        st.warning("Explanations are unavailable for this model version.")

if reference:
    with st.expander("Most influential features across training students"):
        importance = pd.Series(reference["global_mean_absolute_shap"], name="Mean absolute SHAP value")
        st.bar_chart(importance.head(10))
        st.caption("Average absolute contribution on the training data, grouped by original feature.")

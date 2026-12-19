import hashlib
import json
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from explanations import grouped_values

MODELS = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODELS / "final_model.joblib"
INFO_PATH = MODELS / "final_model_info.json"
REFERENCE_PATH = MODELS / "explanation_reference.json"

# Each numeric field uses the same limits as the notebook's cleaning rules.
FIELDS = {
    "Hours_Studied": ("Hours Studied", 168.0, 1.0),
    "Attendance": ("Attendance (%)", 100.0, 1.0),
    "Sleep_Hours": ("Sleep Hours", 24.0, 0.5),
    "Previous_Scores": ("Previous Exam Score (0–100)", 100.0, 1.0),
    "Tutoring_Sessions": ("Tutoring Sessions", None, 1),
    "Physical_Activity": ("Physical Activity", 24.0, 0.5),
}


@st.cache_resource(max_entries=2)
def load_model(model_bytes):
    # Cache the exact bytes we deserialize, even when the filename stays the same.
    return joblib.load(BytesIO(model_bytes))


def matching_reference(model_bytes):
    if not REFERENCE_PATH.is_file():
        return None
    reference = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
    if reference.get("model_sha256") == hashlib.sha256(model_bytes).hexdigest():
        return reference
    return None


def show_model_summary(info):
    st.caption(f"Model · {info['selected_model']}")
    with st.expander("Model performance on the test set"):
        metrics = info["test_metrics"]
        for column, key in zip(st.columns(3), ("MAE", "RMSE", "R2")):
            column.metric("R²" if key == "R2" else key, f"{metrics[key]:.3f}", border=True)
        st.write("MAE is the average error in exam points. RMSE gives larger errors more weight. "
                 "R² measures how much variation in scores the model explains.")
        st.caption("The team examined this test set during development. Results are provisional.")


def numeric_field(name, median):
    label, maximum, step = FIELDS[name]
    number_type = type(step)
    help_text = {
        "Hours_Studied": "Total study hours in a week.",
        "Previous_Scores": "Use a score from an earlier exam, before the exam being predicted.",
    }
    return st.number_input(
        label, min_value=number_type(0), max_value=maximum,
        value=number_type(median), step=step, help=help_text.get(name),
    )


def reset_form():
    # A new form key discards unsubmitted edits as well as the last prediction.
    st.session_state.form_version += 1


def student_form(preprocessor):
    st.session_state.setdefault("form_version", 0)
    numeric, categorical = preprocessor.transformers_[:2]
    medians = numeric[1].named_steps["imputer"].statistics_
    categories = categorical[1].named_steps["onehot"].categories_
    answers = {}
    with st.form(f"student_{st.session_state.form_version}"):
        st.subheader("Study habits and scores")
        columns = st.columns(2)
        for i, (name, median) in enumerate(zip(numeric[2], medians)):
            with columns[i % 2]:
                answers[name] = numeric_field(name, median)
        st.subheader("Learning environment and background")
        columns = st.columns(2)
        for i, (name, options) in enumerate(zip(categorical[2], categories)):
            answers[name] = columns[i % 2].selectbox(name.replace("_", " "), list(options))
        with st.container(horizontal=True):
            submitted = st.form_submit_button("Predict exam score", type="primary")
            st.form_submit_button("Reset", on_click=reset_form)
    return answers if submitted else None


def explain_prediction(model, student, reference):
    base, contributions = grouped_values(model, student, reference)
    effects = contributions.iloc[0].sort_values(key=abs, ascending=False)
    effects.index = effects.index.str.replace("_", " ")
    st.subheader("Why this prediction?")
    st.write(f"The model starts at a training average of **{base:.2f}** points. "
             f"Your inputs bring the estimate to **{base + effects.sum():.2f}** before rounding.")
    for name, points in effects.head(3).items():
        st.markdown(f"- **{name}** {points:+.2f} points")
    st.caption("Positive values raise the estimate and negative values lower it. "
               "These contributions describe the model and cannot establish cause and effect.")
    with st.expander("All 19 contributions"):
        st.bar_chart(effects.rename_axis("Feature").rename("Score contribution"),
                     horizontal=True, sort=False, height=520)


def show_result(model, student, reference):
    prediction = float(model.predict(student)[0])
    if not 0 <= prediction <= 100:
        st.warning("The estimate falls outside the exam scale. Check the inputs before using this result.")
        return
    st.success(f"Predicted exam score: {prediction:.0f} / 100")
    st.caption("This is an estimate. Actual exam results can differ.")
    if reference:
        explain_prediction(model, student, reference)
    else:
        st.warning("Explanations are unavailable for this model version.")
    with st.expander("Review submitted input"):
        st.dataframe(student, width="stretch", hide_index=True)


st.set_page_config(page_title="Student Exam Score Predictor", page_icon="🎓", layout="wide")
st.title("Student Exam Score Prediction")
if not MODEL_PATH.is_file() or not INFO_PATH.is_file():
    st.error("The model or its metadata is missing. Check the models folder.")
    st.stop()

model_bytes = MODEL_PATH.read_bytes()
model = load_model(model_bytes)
info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
reference = matching_reference(model_bytes)
pipeline = getattr(model, "regressor_", model)
if (type(pipeline.named_steps["model"]).__name__ != info["estimator"]
        or list(pipeline.feature_names_in_) != info["feature_columns"]):
    st.error("The model and its metadata do not match. Deploy the files from the same training run.")
    st.stop()

show_model_summary(info)
st.write("Enter a student's details to estimate their next exam score and explore the factors behind it.")
answers = student_form(pipeline.named_steps["preprocess"])
if answers:
    student = pd.DataFrame([answers], columns=info["feature_columns"])
    show_result(model, student, reference)

if reference:
    with st.expander("Most influential features across training students"):
        importance = pd.Series(reference["global_mean_absolute_shap"]).nlargest(10)
        importance.index = importance.index.str.replace("_", " ")
        st.bar_chart(importance.rename("Mean absolute SHAP value"), horizontal=True, sort=False)
        st.caption("Average size of each feature's contribution in exam points across the training set.")

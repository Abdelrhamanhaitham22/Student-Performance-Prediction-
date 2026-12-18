"""Interventional SHAP values for the fitted linear Huber model."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd


def components(model):
    pipeline = getattr(model, "regressor_", model)
    preprocess = pipeline.named_steps["preprocess"]
    estimator = pipeline.named_steps["model"]
    numeric = list(preprocess.transformers_[0][2])
    categorical = list(preprocess.transformers_[1][2])
    encoder = preprocess.named_transformers_["categorical"].named_steps["onehot"]
    groups = numeric.copy()
    for name, categories in zip(categorical, encoder.categories_):
        groups.extend([name] * len(categories))
    coef = np.asarray(estimator.coef_).reshape(-1)
    if len(groups) != len(coef):
        raise ValueError("Feature grouping does not match the fitted model.")
    return preprocess, estimator, coef, groups


def transformed_values(preprocess, frame):
    values = preprocess.transform(frame)
    return values.toarray() if hasattr(values, "toarray") else np.asarray(values)


def grouped_values(model, frame, reference):
    preprocess, estimator, coef, groups = components(model)
    values = transformed_values(preprocess, frame)
    mean = np.asarray(reference["transformed_mean"], dtype=float)
    if mean.shape != coef.shape:
        raise ValueError("Explanation reference does not match the model.")
    contributions = (values - mean) * coef
    grouped = pd.DataFrame(contributions, columns=groups).T.groupby(level=0, sort=False).sum().T
    base = float(estimator.intercept_ + mean @ coef)
    return base, grouped


def make_reference(model, training_features):
    preprocess, estimator, coef, groups = components(model)
    values = transformed_values(preprocess, training_features)
    mean = values.mean(axis=0)
    reference = {"transformed_mean": mean.tolist()}
    base, grouped = grouped_values(model, training_features, reference)
    reference["base_value"] = base
    reference["global_mean_absolute_shap"] = {
        key: float(value) for key, value in grouped.abs().mean().sort_values(ascending=False).items()
    }
    return reference


def main():
    import joblib
    from sklearn.model_selection import train_test_split
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="StudentPerformanceFactors.csv")
    parser.add_argument("--model", default="models/final_model.joblib")
    parser.add_argument("--output", default="models/explanation_reference.json")
    parser.add_argument("--example", action="store_true")
    args = parser.parse_args()
    data = pd.read_csv(args.data).drop_duplicates().copy()
    ranges = {
        "Hours_Studied": (0, 168), "Attendance": (0, 100),
        "Sleep_Hours": (0, 24), "Previous_Scores": (0, 100),
        "Tutoring_Sessions": (0, None), "Physical_Activity": (0, 24),
        "Exam_Score": (0, 100),
    }
    for name, (low, high) in ranges.items():
        invalid = data[name] < low
        if high is not None:
            invalid |= data[name] > high
        data.loc[invalid, name] = np.nan
    data = data.dropna(subset=["Exam_Score"])
    features = data.drop(columns=["Exam_Score"])
    train, _ = train_test_split(features, test_size=0.2, random_state=42)
    model = joblib.load(args.model)
    reference = make_reference(model, train)
    reference["model_sha256"] = hashlib.sha256(Path(args.model).read_bytes()).hexdigest()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    base, contributions = grouped_values(model, train.head(10), reference)
    pipeline = getattr(model, "regressor_", model)
    assert np.allclose(base + contributions.sum(axis=1), pipeline.predict(train.head(10)))
    print("Saved and verified", output)
    print(pd.Series(reference["global_mean_absolute_shap"]).head(10))
    if args.example:
        base, example = grouped_values(model, train.head(1), reference)
        print(f"Example reference score: {base:.2f}")
        print("Example contributions:")
        print(example.iloc[0].sort_values(key=abs, ascending=False).head(10))
        print(f"Unrounded prediction: {base + example.iloc[0].sum():.2f}")


if __name__ == "__main__":
    main()

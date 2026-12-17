
import joblib
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# -----------------------------
# 1. Load dataset
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

data_path = BASE_DIR / "data" / "enquiries.csv"
df = pd.read_csv(data_path)

# enquiry_id is an identifier, not a prediction feature.
# outcome is the target and must never be an input feature.
X = df.drop(columns=["enquiry_id", "outcome"])
y = (df["outcome"] == "Joined").astype(int)

categorical_features = [
    "course",
    "source",
    "location"
]

numeric_features = [
    "response_time_minutes",
    "follow_ups"
]

# -----------------------------
# 2. Split dataset
# -----------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Dataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# -----------------------------
# 3. Preprocessing
# -----------------------------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features)
])

# -----------------------------
# 4. Define candidate models
# -----------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=1
    )
}

# -----------------------------
# 5. Train and compare models
# -----------------------------

results = []
trained_models = {}
thresholds = np.round(np.linspace(0.20, 0.80, 61), 2)

for model_name, classifier in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    validation_probabilities = pipeline.predict_proba(X_val)[:, 1]

    # Evaluate candidate thresholds strictly on validation data.
    threshold_scores = []
    legacy_best_accuracy = -1.0
    legacy_threshold = 0.50

    for threshold in thresholds:
        validation_predictions = (
            validation_probabilities >= threshold
        ).astype(int)

        accuracy = accuracy_score(
            y_val,
            validation_predictions
        )
        f1_val = f1_score(
            y_val,
            validation_predictions,
            zero_division=0
        )

        threshold_scores.append({
            "threshold": float(threshold),
            "accuracy": float(accuracy),
            "f1": float(f1_val)
        })

        # Track the previous lowest-tied rule for audit transparency.
        if accuracy > legacy_best_accuracy:
            legacy_best_accuracy = float(accuracy)
            legacy_threshold = float(threshold)

    best_accuracy = max(item["accuracy"] for item in threshold_scores)
    tied_candidates = [
        item for item in threshold_scores
        if np.isclose(item["accuracy"], best_accuracy)
    ]

    # Break ties on validation accuracy by choosing the threshold closest to 0.50,
    # then highest validation F1, then larger threshold (>= 0.50 preferred).
    chosen = min(
        tied_candidates,
        key=lambda item: (
            round(abs(item["threshold"] - 0.50), 6),
            -item["f1"],
            -item["threshold"]
        )
    )

    best_threshold = chosen["threshold"]
    best_val_f1 = chosen["f1"]
    tied_values = [item["threshold"] for item in tied_candidates]

    results.append({
        "model": model_name,
        "validation_accuracy": best_accuracy,
        "validation_f1": best_val_f1,
        "threshold": best_threshold,
        "previous_threshold": legacy_threshold,
        "tied_thresholds": tied_values
    })

    trained_models[model_name] = pipeline

    print(
        f"{model_name}: "
        f"Validation Accuracy = {best_accuracy:.4f}, "
        f"Threshold = {best_threshold:.2f} "
        f"(Previous tied pick = {legacy_threshold:.2f}, "
        f"Tied at max acc = {tied_values})"
    )

# -----------------------------
# 6. Select best model
# -----------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["validation_accuracy", "validation_f1"],
    ascending=[False, False]
)

best_row = results_df.iloc[0]
best_model_name = best_row["model"]
best_threshold = float(best_row["threshold"])
previous_threshold = float(best_row["previous_threshold"])
tied_thresholds = best_row["tied_thresholds"]

best_model = trained_models[best_model_name]

print("\nModel comparison:")
print(results_df[["model", "validation_accuracy", "validation_f1", "threshold", "previous_threshold"]].to_string(index=False))

print("\nSelected model:", best_model_name)
print(f"Selected threshold: {best_threshold:.2f} (previous: {previous_threshold:.2f})")

# -----------------------------
# 7. Final test evaluation
# -----------------------------

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

accuracy = accuracy_score(y_test, test_predictions)
precision = precision_score(y_test, test_predictions, zero_division=0)
recall = recall_score(y_test, test_predictions, zero_division=0)
f1 = f1_score(y_test, test_predictions, zero_division=0)

report = classification_report(
    y_test,
    test_predictions,
    target_names=["Not Joined", "Joined"],
    zero_division=0
)

matrix = confusion_matrix(y_test, test_predictions)

print("\nFINAL TEST RESULTS")
print("-----------------------------")
print(f"Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nClassification Report:")
print(report)

print("Confusion Matrix:")
print(matrix)

# -----------------------------
# 8. Build training-only metadata & save bundle
# -----------------------------

# Stratify background sample across (source, outcome) strictly from X_train
# so inference/explanations never depend on validation or test data.
bg_strata = X_train["source"].astype(str) + "_" + y_train.astype(str)
background_sample, _, _, _ = train_test_split(
    X_train,
    y_train,
    train_size=40,
    random_state=42,
    stratify=bg_strata
)
background_sample = background_sample.reset_index(drop=True)

valid_values = {
    "course": sorted(X_train["course"].unique().tolist()),
    "source": sorted(X_train["source"].unique().tolist()),
    "location": sorted(X_train["location"].unique().tolist()),
    "response_time_minutes": {
        "min": int(X_train["response_time_minutes"].min()),
        "max": int(X_train["response_time_minutes"].max())
    },
    "follow_ups": {
        "min": int(X_train["follow_ups"].min()),
        "max": int(X_train["follow_ups"].max())
    }
}

model_path = BASE_DIR / "models" / "lead_scoring_model.pkl"
model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump({
    "model": best_model,
    "threshold": best_threshold,
    "previous_threshold": previous_threshold,
    "threshold_selection_rule": (
        "Maximize validation accuracy; break ties by closest distance to 0.50, "
        "then highest validation F1."
    ),
    "model_name": best_model_name,
    "features": list(X.columns),
    "background_data": background_sample,
    "valid_values": valid_values
}, model_path)

# -----------------------------
# 9. Save evaluation report
# -----------------------------

report_path = BASE_DIR / "reports" / "model_evaluation.txt"
report_path.parent.mkdir(parents=True, exist_ok=True)

comparison_cols = [
    "model",
    "validation_accuracy",
    "validation_f1",
    "threshold",
    "previous_threshold"
]

with open(report_path, "w", encoding="utf-8") as file:

    file.write("LEADIQ MODEL EVALUATION\n")
    file.write("=======================\n\n")

    file.write("Dataset: 2,000 synthetic enquiries\n")
    file.write("Split: 70% training, 15% validation, 15% testing\n")
    file.write("Target: Joined\n\n")

    file.write("MODEL COMPARISON\n")
    file.write(results_df[comparison_cols].to_string(index=False))
    file.write("\n\n")

    file.write(f"Selected model: {best_model_name}\n")
    file.write(f"Selected threshold: {best_threshold:.2f}\n")
    file.write(f"Previous threshold: {previous_threshold:.2f}\n")
    file.write(
        "Threshold selection note: Thresholds "
        f"{[round(t, 2) for t in tied_thresholds]} tied at "
        f"{best_row['validation_accuracy']:.4f} validation accuracy. "
        "The previous loop kept the lowest tied value "
        f"({previous_threshold:.2f}); tie-breaking by proximity to 0.50 "
        f"selected {best_threshold:.2f}.\n\n"
    )

    file.write("FINAL TEST RESULTS\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n\n")

    file.write("CLASSIFICATION REPORT\n")
    file.write(report)

    file.write("\nCONFUSION MATRIX\n")
    file.write(str(matrix))

print("\nModel saved:", model_path)
print("Evaluation report saved:", report_path)

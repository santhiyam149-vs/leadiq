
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
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}

# -----------------------------
# 5. Train and compare models
# -----------------------------

results = []
trained_models = {}

for model_name, classifier in models.items():

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    validation_probabilities = pipeline.predict_proba(X_val)[:, 1]

    # Select threshold using validation accuracy only.
    thresholds = np.arange(0.20, 0.81, 0.01)

    best_threshold = 0.50
    best_accuracy = -1

    for threshold in thresholds:

        validation_predictions = (
            validation_probabilities >= threshold
        ).astype(int)

        accuracy = accuracy_score(
            y_val,
            validation_predictions
        )

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = float(threshold)

    results.append({
        "model": model_name,
        "validation_accuracy": best_accuracy,
        "threshold": best_threshold
    })

    trained_models[model_name] = pipeline

    print(
        f"{model_name}: "
        f"Validation Accuracy = {best_accuracy:.4f}, "
        f"Threshold = {best_threshold:.2f}"
    )

# -----------------------------
# 6. Select best model
# -----------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="validation_accuracy",
    ascending=False
)

best_model_name = results_df.iloc[0]["model"]
best_threshold = float(results_df.iloc[0]["threshold"])

best_model = trained_models[best_model_name]

print("\nModel comparison:")
print(results_df.to_string(index=False))

print("\nSelected model:", best_model_name)
print("Selected threshold:", best_threshold)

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
# 8. Save model and threshold
# -----------------------------

model_path = BASE_DIR / "models" / "lead_scoring_model.pkl"
model_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump({
    "model": best_model,
    "threshold": best_threshold,
    "model_name": best_model_name,
    "features": list(X.columns)
}, model_path)

# -----------------------------
# 9. Save evaluation report
# -----------------------------

report_path = BASE_DIR / "reports" / "model_evaluation.txt"
report_path.parent.mkdir(parents=True, exist_ok=True)

with open(report_path, "w", encoding="utf-8") as file:

    file.write("LEADIQ MODEL EVALUATION\n")
    file.write("=======================\n\n")

    file.write("Dataset: 2,000 synthetic enquiries\n")
    file.write("Split: 70% training, 15% validation, 15% testing\n")
    file.write("Target: Joined\n\n")

    file.write("MODEL COMPARISON\n")
    file.write(results_df.to_string(index=False))
    file.write("\n\n")

    file.write(f"Selected model: {best_model_name}\n")
    file.write(f"Selected threshold: {best_threshold:.2f}\n\n")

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

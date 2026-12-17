
import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from app.scoring import score_enquiry


# ---------------------------------
# 1. Set project paths
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "enquiries.csv"
MODEL_PATH = BASE_DIR / "models" / "lead_scoring_model.pkl"
REPORT_PATH = BASE_DIR / "reports" / "system_evaluation.txt"
CASES_PATH = BASE_DIR / "reports" / "evaluation_test_cases.csv"


# ---------------------------------
# 2. Load dataset and trained model
# ---------------------------------

df = pd.read_csv(DATA_PATH)
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
threshold = bundle["threshold"]

X = df.drop(columns=["enquiry_id", "outcome"])
y = (df["outcome"] == "Joined").astype(int)


# ---------------------------------
# 3. Recreate the original data split
# ---------------------------------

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


# ---------------------------------
# 4. Select 20 unseen test cases
# ---------------------------------

sample_X = X_test.sample(
    n=20,
    random_state=42
)

sample_y = y_test.loc[sample_X.index]


# ---------------------------------
# 5. Predict and evaluate
# ---------------------------------

probabilities = model.predict_proba(sample_X)[:, 1]

predictions = (
    probabilities >= threshold
).astype(int)

actual_labels = sample_y.to_numpy()

accuracy = accuracy_score(actual_labels, predictions)
precision = precision_score(
    actual_labels, predictions, zero_division=0
)
recall = recall_score(
    actual_labels, predictions, zero_division=0
)
f1 = f1_score(
    actual_labels, predictions, zero_division=0
)

matrix = confusion_matrix(
    actual_labels,
    predictions,
    labels=[0, 1]
)


# ---------------------------------
# 6. Test the complete scoring system
# ---------------------------------

case_results = []

for case_number, (index, row) in enumerate(sample_X.iterrows(), start=1):

    enquiry = row.to_dict()

    result = score_enquiry(enquiry)

    actual = int(sample_y.loc[index])
    predicted = int(predictions[case_number - 1])

    case_results.append({
        "test_case": case_number,
        "course": enquiry["course"],
        "source": enquiry["source"],
        "location": enquiry["location"],
        "response_time_minutes": enquiry["response_time_minutes"],
        "follow_ups": enquiry["follow_ups"],
        "actual_outcome": "Joined" if actual == 1 else "Not Joined",
        "predicted_outcome": "Joined" if predicted == 1 else "Not Joined",
        "correct": "Yes" if actual == predicted else "No",
        "lead_score": result["lead_score"],
        "priority": result["priority"],
        "next_action": result["next_action"]
    })


# ---------------------------------
# 7. Save test cases as CSV
# ---------------------------------

results_df = pd.DataFrame(case_results)

CASES_PATH.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(CASES_PATH, index=False)


# ---------------------------------
# 8. Generate evaluation report
# ---------------------------------

report = f"""
LEADIQ SYSTEM EVALUATION
========================

Evaluation dataset:
- Total synthetic records: {len(df)}
- Training records: {len(X_train)}
- Validation records: {len(X_val)}
- Testing records: {len(X_test)}
- Selected evaluation cases: 20

Model:
- Name: {bundle["model_name"]}
- Decision threshold: {threshold:.2f}

20-CASE EVALUATION RESULTS
--------------------------
Accuracy:  {accuracy:.4f} ({accuracy * 100:.2f}%)
Precision: {precision:.4f} ({precision * 100:.2f}%)
Recall:    {recall:.4f} ({recall * 100:.2f}%)
F1 Score:  {f1:.4f} ({f1 * 100:.2f}%)

Confusion Matrix:
Rows = Actual (Not Joined, Joined)
Columns = Predicted (Not Joined, Joined)

{matrix}

CASE RESULTS
------------
Correct predictions: {(actual_labels == predictions).sum()} / 20
Incorrect predictions: {(actual_labels != predictions).sum()} / 20

COST ESTIMATE
-------------
The prediction system uses a locally loaded Scikit-learn model.
It does not call a paid LLM or external prediction API.

External AI API cost per 100 requests: $0.

This excludes the cost of hosting, server computing,
electricity, and other infrastructure.

SYNTHETIC DATA LIMITATIONS
-------------------------
The dataset is artificially generated using predefined assumptions.
The model may learn these assumptions rather than real student behaviour.

The reported performance is based on synthetic test data.
It does not guarantee similar performance with real coaching institute data.

REAL-WORLD IMPROVEMENTS
----------------------
With permission, anonymised historical enquiry data could be used.
The model should then be retrained and evaluated on separate real records.

Real-world evaluation should also check:
- Missing and inconsistent records.
- Changes in student behaviour over time.
- Differences across courses and locations.
- Prediction reliability and possible bias.

Predictions should support staff decisions, not replace human judgement.
"""

REPORT_PATH.write_text(report, encoding="utf-8")

print("20-case evaluation completed.")
print(results_df.to_string(index=False))

print("\nEvaluation metrics:")
print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")

print("\nConfusion Matrix:")
print(matrix)

print("\nFiles saved:")
print(CASES_PATH)
print(REPORT_PATH)

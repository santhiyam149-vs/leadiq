
import joblib
import pandas as pd
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "lead_scoring_model.pkl"
DATASET_PATH = BASE_DIR / "data" / "enquiries.csv"


# Load trained model
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]

# Load synthetic dataset
df = pd.read_csv(DATASET_PATH)


# Establish typical values and valid categories
baseline = {}
valid_values = {}

for feature in features:

    if pd.api.types.is_numeric_dtype(df[feature]):
        baseline[feature] = float(df[feature].median())

        valid_values[feature] = {
            "min": float(df[feature].min()),
            "max": float(df[feature].max())
        }

    else:
        baseline[feature] = df[feature].mode()[0]
        valid_values[feature] = df[feature].unique().tolist()


def validate_enquiry(enquiry):
    """Validate all required enquiry fields."""

    missing = [
        feature for feature in features
        if feature not in enquiry
    ]

    if missing:
        raise ValueError(
            f"Missing required fields: {', '.join(missing)}"
        )

    for feature in features:

        value = enquiry[feature]

        if value is None:
            raise ValueError(f"{feature} cannot be empty.")

        if isinstance(value, str) and not value.strip():
            raise ValueError(f"{feature} cannot be empty.")

        if feature in ["response_time_minutes", "follow_ups"]:

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"{feature} must be a number."
                )

            if not float(value).is_integer():
                raise ValueError(
                    f"{feature} must be a whole number."
                )

            if feature == "response_time_minutes" and value <= 0:
                raise ValueError(
                    "Response time must be greater than zero."
                )

            if feature == "follow_ups" and value < 0:
                raise ValueError(
                    "Follow-ups cannot be negative."
                )

        else:

            if not isinstance(value, str):
                raise ValueError(
                    f"{feature} must be text."
                )

            if value not in valid_values[feature]:
                raise ValueError(
                    f"Invalid {feature}: {value}. "
                    f"Allowed values: {valid_values[feature]}"
                )


def get_join_probability(data):
    """Return the probability of an enquiry joining."""

    probabilities = model.predict_proba(data)[0]

    joined_index = list(model.classes_).index(1)

    return float(probabilities[joined_index])


def describe_feature_effect(feature, value, effect):
    """Explain the estimated impact of an individual feature."""

    direction = (
        "increased" if effect > 0 else "reduced"
    )

    impact = abs(effect) * 100

    descriptions = {
        "response_time_minutes": (
            f"Response time of {value} minutes"
        ),
        "follow_ups": (
            f"{value} follow-ups"
        ),
        "source": (
            f"{value} enquiry source"
        ),
        "course": (
            f"{value} course"
        ),
        "location": (
            f"{value} location"
        )
    }

    description = descriptions.get(
        feature,
        f"{feature}: {value}"
    )

    return (
        f"{description} {direction} the predicted joining "
        f"probability by approximately {impact:.1f} percentage "
        f"points compared with its typical value."
    )


def score_enquiry(enquiry):
    """Generate lead score, explanations, priority and next action."""

    # Validate input
    validate_enquiry(enquiry)

    # Prepare input in model feature order
    input_data = pd.DataFrame([
        {feature: enquiry[feature] for feature in features}
    ])

    # Predict joining probability
    actual_probability = get_join_probability(input_data)

    # Generate lead score
    lead_score = round(actual_probability * 100)

    # Predict outcome using saved threshold
    prediction = (
        "Joined"
        if actual_probability >= threshold
        else "Not Joined"
    )

    # Compare individual features against typical values
    feature_effects = []

    for feature in features:

        counterfactual = input_data.copy()

        counterfactual.loc[0, feature] = baseline[feature]

        comparison_probability = get_join_probability(
            counterfactual
        )

        effect = actual_probability - comparison_probability

        if abs(effect) > 0.0001:

            feature_effects.append({
                "feature": feature,
                "value": enquiry[feature],
                "effect": effect
            })

    # Sort by strongest absolute effect
    feature_effects.sort(
        key=lambda item: abs(item["effect"]),
        reverse=True
    )

    # Select up to three measurable explanations
    reasons = []

    for item in feature_effects[:3]:

        reasons.append({
            "feature": item["feature"],
            "type": (
                "positive" if item["effect"] > 0
                else "negative"
            ),
            "explanation": describe_feature_effect(
                item["feature"],
                item["value"],
                item["effect"]
            )
        })

    # Add transparent fallback entries if fewer than three
    # measurable individual impacts are available.
    while len(reasons) < 3:

        reasons.append({
            "feature": None,
            "type": "unavailable",
            "explanation": (
                "No additional feature showed a measurable "
                "individual impact in this comparison."
            )
        })

    # Determine priority and next action
    if lead_score >= 70:
        priority = "High"
        next_action = "Call today"

    elif lead_score >= 40:
        priority = "Medium"
        next_action = "Send fee details"

    else:
        priority = "Low"
        next_action = "Follow up in 3 days"

    # Return complete prediction result
    return {
        "lead_score": lead_score,
        "joining_probability": round(actual_probability, 4),
        "prediction": prediction,
        "priority": priority,
        "reasons": reasons,
        "next_action": next_action
    }

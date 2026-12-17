
from math import factorial
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "lead_scoring_model.pkl"
DATASET_PATH = BASE_DIR / "data" / "enquiries.csv"

# Minimum absolute Shapley probability shift (0.5 percentage points)
# required before reporting a feature as a reliable explanation.
MIN_RELIABLE_EFFECT = 0.005

DEFAULT_VALID_VALUES = {
    "course": [
        "AI",
        "Data Science",
        "Full Stack",
        "Machine Learning",
        "Python",
        "Web Development"
    ],
    "source": ["Instagram", "Referral", "Walk-in"],
    "location": ["Mumbai", "Nashik", "Navi Mumbai", "Other", "Pune", "Thane"],
    "response_time_minutes": {"min": 5, "max": 600},
    "follow_ups": {"min": 0, "max": 8}
}


# Load trained model bundle
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
threshold = float(bundle["threshold"])
features = list(bundle["features"])

# Ensure single-threaded inference to avoid per-request joblib thread-pool overhead
_preprocessor = model.named_steps["preprocessor"]
_classifier = model.named_steps["classifier"]
if hasattr(_classifier, "n_jobs"):
    _classifier.n_jobs = 1

_joined_index = list(_classifier.classes_).index(1)


def _load_valid_values():
    """Return allowed feature categories and numeric bounds."""
    if "valid_values" in bundle:
        return bundle["valid_values"]
    if DATASET_PATH.exists():
        df_fallback = pd.read_csv(DATASET_PATH)
        loaded = {}
        for feature in features:
            if pd.api.types.is_numeric_dtype(df_fallback[feature]):
                loaded[feature] = {
                    "min": int(df_fallback[feature].min()),
                    "max": int(df_fallback[feature].max())
                }
            else:
                loaded[feature] = sorted(df_fallback[feature].unique().tolist())
        return loaded
    return DEFAULT_VALID_VALUES


def _load_background_dataframe():
    """Return training-only background sample for Interventional Shapley."""
    if "background_data" in bundle:
        return bundle["background_data"][features].copy()
    if DATASET_PATH.exists():
        df_fallback = pd.read_csv(DATASET_PATH)
        return df_fallback[features].sample(n=40, random_state=42).reset_index(drop=True)
    raise RuntimeError(
        "Model bundle does not contain background_data and dataset file was not found."
    )


valid_values = _load_valid_values()
_background_df = _load_background_dataframe()

# Precompute Shapley artifacts once at startup for low-latency scoring
_output_names = list(_preprocessor.get_feature_names_out())
_feature_col_groups = [
    [
        idx for idx, name in enumerate(_output_names)
        if (
            name == f"numeric__{feature}"
            if feature in ("response_time_minutes", "follow_ups")
            else name.startswith(f"categorical__{feature}_")
        )
    ]
    for feature in features
]

_num_features = len(features)
_shap_weights = [
    factorial(size) * factorial(_num_features - size - 1) / factorial(_num_features)
    for size in range(_num_features)
]
_coalition_masks = list(range(1, (1 << _num_features) - 1))

_bg_transformed = _preprocessor.transform(_background_df)
if hasattr(_bg_transformed, "toarray"):
    _bg_transformed = _bg_transformed.toarray()
_background_matrix = np.asarray(_bg_transformed, dtype=np.float32)
_background_size = len(_background_matrix)
_background_mean_prob = float(
    _classifier.predict_proba(_background_matrix)[:, _joined_index].mean()
)
_base_coalition_batch = np.tile(_background_matrix, (len(_coalition_masks), 1))

# Keep baseline dictionary exposed for backward compatibility / diagnostics
baseline = {
    feature: (
        float(_background_df[feature].median())
        if feature in ("response_time_minutes", "follow_ups")
        else str(_background_df[feature].mode()[0])
    )
    for feature in features
}


def validate_enquiry(enquiry):
    """Validate all required enquiry fields and training-domain bounds."""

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

        if feature in ("response_time_minutes", "follow_ups"):

            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"{feature} must be an integer."
                )

            float_val = float(value)
            if not math.isfinite(float_val) or not float_val.is_integer():
                raise ValueError(
                    f"{feature} must be a whole number."
                )

            int_val = int(float_val)
            bounds = valid_values[feature]
            min_val, max_val = int(bounds["min"]), int(bounds["max"])

            if feature == "response_time_minutes" and not (min_val <= int_val <= max_val):
                raise ValueError(
                    f"Response time must be between {min_val} and {max_val} minutes."
                )

            if feature == "follow_ups" and not (min_val <= int_val <= max_val):
                raise ValueError(
                    f"Follow-ups must be between {min_val} and {max_val}."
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


def _compute_shapley_effects(input_data):
    """
    Compute exact 5-feature Interventional Shapley attributions against the
    training background sample in a single batched classifier call.
    Returns (actual_probability, {feature: shapley_effect}).
    """
    xt = _preprocessor.transform(input_data)
    if hasattr(xt, "toarray"):
        xt = xt.toarray()
    x_vec = np.asarray(xt, dtype=np.float32)[0]

    batch = np.vstack([x_vec.reshape(1, -1), _base_coalition_batch.copy()])

    for mask_idx, mask in enumerate(_coalition_masks):
        start = 1 + mask_idx * _background_size
        end = start + _background_size
        for feat_idx in range(_num_features):
            if (mask >> feat_idx) & 1:
                cols = _feature_col_groups[feat_idx]
                batch[start:end, cols] = x_vec[cols]

    all_probs = _classifier.predict_proba(batch)[:, _joined_index]
    actual_probability = float(all_probs[0])
    coalition_probs = all_probs[1:].reshape(
        len(_coalition_masks),
        _background_size
    ).mean(axis=1)

    value_table = np.empty(1 << _num_features, dtype=np.float64)
    value_table[0] = _background_mean_prob
    value_table[(1 << _num_features) - 1] = actual_probability
    value_table[1:(1 << _num_features) - 1] = coalition_probs

    shapley_values = {}
    for feat_idx, feature in enumerate(features):
        phi = 0.0
        for mask in range(1 << _num_features):
            if not ((mask >> feat_idx) & 1):
                weight = _shap_weights[mask.bit_count()]
                phi += weight * (
                    value_table[mask | (1 << feat_idx)] - value_table[mask]
                )
        shapley_values[feature] = float(phi)

    return actual_probability, shapley_values


def describe_feature_effect(feature, value, effect):
    """Explain the estimated Shapley impact of an individual feature."""

    direction = (
        "increased" if effect > 0 else "reduced"
    )

    impact = abs(effect) * 100
    display_value = int(value) if feature in ("response_time_minutes", "follow_ups") else value

    descriptions = {
        "response_time_minutes": (
            f"Response time of {display_value} minutes"
        ),
        "follow_ups": (
            f"{display_value} follow-ups"
        ),
        "source": (
            f"{display_value} enquiry source"
        ),
        "course": (
            f"{display_value} course"
        ),
        "location": (
            f"{display_value} location"
        )
    }

    description = descriptions.get(
        feature,
        f"{feature}: {display_value}"
    )

    return (
        f"{description} {direction} the predicted joining "
        f"probability by approximately {impact:.1f} percentage "
        f"points compared with the training baseline."
    )


def score_enquiry(enquiry):
    """Generate lead score, Shapley explanations, priority and next action."""

    # Validate input
    validate_enquiry(enquiry)

    # Prepare input in model feature order
    input_data = pd.DataFrame([
        {feature: enquiry[feature] for feature in features}
    ])

    # Predict joining probability and exact 5-feature Interventional Shapley effects
    actual_probability, shapley_effects = _compute_shapley_effects(input_data)

    # Generate lead score
    lead_score = round(actual_probability * 100)

    # Predict outcome using saved validation-selected threshold
    prediction = (
        "Joined"
        if actual_probability >= threshold
        else "Not Joined"
    )

    # Filter to reliable explanations (>= 0.5 percentage points)
    feature_effects = [
        {
            "feature": feature,
            "value": enquiry[feature],
            "effect": effect
        }
        for feature, effect in shapley_effects.items()
        if abs(effect) >= MIN_RELIABLE_EFFECT
    ]

    # Sort by strongest absolute effect
    feature_effects.sort(
        key=lambda item: abs(item["effect"]),
        reverse=True
    )

    # Select up to three reliable explanations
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

    # Explicitly flag when fewer than three features had reliable individual impact
    while len(reasons) < 3:
        fallback_msg = (
            "No feature showed a reliable individual impact (>= 0.5 percentage "
            "points) compared with the training baseline."
            if len(reasons) == 0
            else "No additional feature showed a reliable individual impact "
            "(>= 0.5 percentage points) compared with the training baseline."
        )
        reasons.append({
            "feature": None,
            "type": "unavailable",
            "explanation": fallback_msg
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

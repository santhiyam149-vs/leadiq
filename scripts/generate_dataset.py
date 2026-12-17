
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibility
np.random.seed(42)

NUM_RECORDS = 2000

# -----------------------------
# 1. Generate enquiry features
# -----------------------------

courses = [
    "Data Science",
    "Python",
    "Web Development",
    "Full Stack",
    "AI",
    "Machine Learning"
]

sources = ["Instagram", "Walk-in", "Referral"]

locations = [
    "Mumbai",
    "Navi Mumbai",
    "Thane",
    "Pune",
    "Nashik",
    "Other"
]

course = np.random.choice(
    courses,
    NUM_RECORDS,
    p=[0.20, 0.20, 0.15, 0.15, 0.15, 0.15]
)

source = np.random.choice(
    sources,
    NUM_RECORDS,
    p=[0.50, 0.25, 0.25]
)

location = np.random.choice(
    locations,
    NUM_RECORDS,
    p=[0.30, 0.25, 0.20, 0.10, 0.05, 0.10]
)

# Response time in minutes
response_time_minutes = np.random.randint(
    5, 601, NUM_RECORDS
)

# Number of follow-ups
follow_ups = np.random.randint(
    0, 9, NUM_RECORDS
)

# -----------------------------
# 2. Assign outcome influences
# -----------------------------

source_effect = {
    "Referral": 1.5,
    "Walk-in": 1.0,
    "Instagram": 0.0
}

course_effect = {
    "Data Science": 0.5,
    "Python": 0.3,
    "Web Development": 0.2,
    "Full Stack": 0.4,
    "AI": 0.6,
    "Machine Learning": 0.5
}

location_effect = {
    "Mumbai": 0.3,
    "Navi Mumbai": 0.25,
    "Thane": 0.2,
    "Pune": 0.1,
    "Nashik": 0.0,
    "Other": -0.1
}

source_score = np.array([source_effect[x] for x in source])
course_score = np.array([course_effect[x] for x in course])
location_score = np.array([location_effect[x] for x in location])

# Faster response time increases the chance of joining
response_score = -0.004 * response_time_minutes

# Follow-ups help linearly up to 5, after which the benefit is capped.
followup_score = 0.30 * np.minimum(follow_ups, 5)

# -----------------------------
# 3. Calculate lead propensity
# -----------------------------

lead_score = (
    -1.0
    + source_score
    + course_score
    + location_score
    + response_score
    + followup_score
)

# -----------------------------
# 4. Generate outcomes
# -----------------------------

# Small amount of randomness keeps the synthetic data
# from being perfectly determined by the input features.
noise = np.random.normal(0, 0.12, NUM_RECORDS)

outcomes = np.where(
    (lead_score + noise) >= 0.35,
    "Joined",
    "Not Joined"
)

# -----------------------------
# 5. Create dataset
# -----------------------------

df = pd.DataFrame({
    "enquiry_id": range(1, NUM_RECORDS + 1),
    "course": course,
    "source": source,
    "location": location,
    "response_time_minutes": response_time_minutes,
    "follow_ups": follow_ups,
    "outcome": outcomes
})

# Shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# -----------------------------
# 6. Save dataset
# -----------------------------

output_path = Path(__file__).resolve().parent.parent / "data" / "enquiries.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

# -----------------------------
# 7. Display summary
# -----------------------------

print("Synthetic dataset generated successfully!")
print(f"\nTotal records: {len(df)}")
print(f"Saved to: {output_path}")

print("\nDataset preview:")
print(df.head())

print("\nOutcome distribution:")
print(df["outcome"].value_counts())

print("\nOutcome percentages:")
print(df["outcome"].value_counts(normalize=True) * 100)

print("\nMissing values:")
print(df.isnull().sum())

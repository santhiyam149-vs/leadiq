
import pandas as pd
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
file_path = project_root / "data" / "enquiries.csv"

data = pd.read_csv(file_path)

print("Dataset shape:", data.shape)

print("\nMissing values:")
print(data.isnull().sum())

print("\nDuplicate enquiry IDs:")
print(data["enquiry_id"].duplicated().sum())

print("\nData types:")
print(data.dtypes)

print("\nOutcome distribution:")
print(data["outcome"].value_counts())

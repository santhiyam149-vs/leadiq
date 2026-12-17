
import pandas as pd
from app.scoring import score_enquiry, features

# Load synthetic enquiries
df = pd.read_csv("data/enquiries.csv")

tested = {}

# Test different enquiries until all priorities are found
for _, row in df.iterrows():

    enquiry = {
        feature: row[feature]
        for feature in features
    }

    result = score_enquiry(enquiry)
    priority = result["priority"]

    if priority not in tested:
        tested[priority] = result

    if len(tested) == 3:
        break


# Display results
print("\n========== Priority Recommendation Tests ==========")

for priority in ["High", "Medium", "Low"]:

    if priority in tested:
        result = tested[priority]

        print(f"\nPriority: {priority}")
        print("Score:", result["lead_score"])
        print("Next Action:", result["next_action"])

    else:
        print(f"\nNo {priority} priority example found.")

print("\n====================================================")

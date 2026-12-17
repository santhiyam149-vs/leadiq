
from app.scoring import score_enquiry


sample_enquiry = {
    "course": "Data Science",
    "source": "Referral",
    "location": "Mumbai",
    "response_time_minutes": 20,
    "follow_ups": 4
}


try:
    result = score_enquiry(sample_enquiry)

    print("\n========== LeadIQ Prediction ==========")

    print("Lead Score:", result["lead_score"], "/100")
    print("Joining Probability:", result["joining_probability"])
    print("Prediction:", result["prediction"])
    print("Priority:", result["priority"])

    print("\nTop Reasons:")

    for index, reason in enumerate(result["reasons"], start=1):
        print(f"{index}. {reason}")

    print("\n=======================================")

except Exception as error:
    print("Error:", error)

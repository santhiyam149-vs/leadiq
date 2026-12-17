# LeadIQ – AI-Powered Lead Scoring System

LeadIQ is a machine learning-based lead scoring system designed for coaching institutes. It predicts the likelihood of a student enquiry converting into an admission and helps institutes prioritise enquiries for follow-up.

The system assigns each enquiry a score between 0 and 100, explains the factors influencing the prediction, categorises the lead by priority, and recommends the next action.

## Key Features

- **Lead Scoring:** Assigns a score from 0–100 based on predicted joining probability.
- **Conversion Prediction:** Predicts whether an enquiry is likely to result in an admission.
- **Explainable Predictions:** Provides up to three explanations based on feature comparisons.
- **Lead Prioritisation:** Categorises enquiries as High, Medium or Low priority.
- **Smart Recommendations:** Suggests the next action based on lead priority.
- **REST API:** Provides predictions through a FastAPI endpoint.
- **Input Validation:** Handles missing, invalid and out-of-range inputs.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model | Random Forest Classifier |
| API | FastAPI |
| Validation | Pydantic |
| Model Storage | Joblib |
| Version Control | Git, GitHub |

## Dataset

The project uses a synthetic dataset containing 2,000 coaching institute enquiries.

Each record contains:

| Feature | Description |
|---|---|
| Course | Course selected by the student |
| Source | Instagram, Walk-in or Referral |
| Location | Enquiry location |
| Response Time | Time taken to respond, in minutes |
| Follow-ups | Number of follow-up interactions |
| Outcome | Joined or Not Joined |

The dataset was generated programmatically using predefined assumptions and relationships between enquiry characteristics and admission outcomes.

A fixed random seed was used to make dataset generation reproducible.

**Important:** The dataset is synthetic and does not contain actual student or customer information.

## Machine Learning Approach

LeadIQ compares three classification algorithms:

1. Logistic Regression
2. Random Forest
3. Extra Trees

The model with the best validation accuracy is selected.

Random Forest was selected for the final implementation.

### Data Splitting

The dataset is divided into:

- Training: 70% (1,400 records)
- Validation: 15% (300 records)
- Testing: 15% (300 records)

Stratified splitting with a fixed random state is used.

The target variable is `outcome`. It is not included among the prediction input features.

### Prediction Process

The selected model predicts the probability of an enquiry resulting in an admission.

This probability is converted into a score between 0 and 100.

A decision threshold selected using validation data determines the predicted outcome.

### Explainability

The system compares the predicted probability with predictions obtained by changing individual enquiry features to typical dataset values.

The most measurable feature effects are used to generate explanations.

These explanations are approximate comparisons, not formal SHAP values or causal effects.

## Lead Prioritisation

| Lead Score | Priority | Recommended Action |
|---|---|---|
| 70–100 | High | Call today |
| 40–69 | Medium | Send fee details |
| 0–39 | Low | Follow up in 3 days |

## API Usage

LeadIQ provides a REST API using FastAPI.

### Run Locally

Clone the repository:

```bash
git clone https://github.com/santhiyam149-vs/leadiq.git
cd leadiq
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn app.main:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

### Prediction Endpoint

**POST** `/predict`

Example request:

```json
{
  "course": "Data Science",
  "source": "Referral",
  "location": "Mumbai",
  "response_time_minutes": 20,
  "follow_ups": 4
}
```

Example response:

```json
{
  "lead_score": 98,
  "joining_probability": 0.9767,
  "prediction": "Joined",
  "priority": "High",
  "reasons": [
    {
      "feature": "source",
      "type": "positive",
      "explanation": "Referral enquiry source increased the predicted joining probability by approximately 9.6 percentage points compared with its typical value."
    },
    {
      "feature": "response_time_minutes",
      "type": "positive",
      "explanation": "Response time of 20 minutes increased the predicted joining probability by approximately 4.4 percentage points compared with its typical value."
    },
    {
      "feature": null,
      "type": "unavailable",
      "explanation": "No additional feature showed a measurable individual impact in this comparison."
    }
  ],
  "next_action": "Call today"
}
```

## Model Evaluation

The model was evaluated on a separate test set of 300 synthetic enquiries.

| Metric | Result |
|---|---:|
| Accuracy | 92.33% |
| Precision | 88.28% |
| Recall | 93.39% |
| F1-score | 90.76% |

### Confusion Matrix

| | Predicted Not Joined | Predicted Joined |
|---|---:|---:|
| Actual Not Joined | 164 | 15 |
| Actual Joined | 8 | 113 |

### Additional Evaluation

A separate evaluation of 20 selected test cases produced:

- Accuracy: 90%
- Precision: 81.82%
- Recall: 100%
- F1-score: 90%

The system was also tested for missing required fields, invalid categories, zero response time and negative follow-up values.

All five API validation tests returned their expected HTTP status codes.

### Cost Estimation

The prediction system uses a locally loaded Scikit-learn model and does not depend on a paid LLM or external AI prediction API.

- External AI API cost per 100 requests: $0.
- Hosting, server computing and infrastructure costs are not included.

## Limitations and Assumptions

- The dataset is synthetically generated and reflects predefined assumptions.
- Evaluation metrics represent performance on synthetic test data, not actual coaching institute enquiries.
- Real student behaviour may differ from the patterns learned by the model.
- Feature explanations are approximate comparisons and do not establish causation.
- Recommendations are rule-based and should support, not replace, human decisions.

### Future Improvements

- Evaluate the system using permission-based, anonymised historical enquiry data.
- Improve model performance through real-world validation.
- Add prediction confidence and manual-review indicators.
- Monitor changes in enquiry patterns and retrain the model when necessary.
- Develop a dashboard to view and sort enquiries by lead score.

## Project Structure

```text
leadiq/
│
├── app/
│   ├── __init__.py
│   ├── scoring.py
│   └── main.py
│
├── data/
│   └── enquiries.csv
│
├── models/
│   └── lead_scoring_model.pkl
│
├── scripts/
│   ├── generate_dataset.py
│   ├── check_dataset.py
│   ├── train_model.py
│   ├── test_scoring.py
│   ├── test_priority.py
│   └── evaluate_system.py
│
├── reports/
│   ├── model_evaluation.txt
│   ├── system_evaluation.txt
│   └── evaluation_test_cases.csv
│
├── requirements.txt
└── README.md
```

## Project Status

**Implemented:**
- Synthetic dataset generation (2,000 records).
- Machine learning model training and evaluation.
- Lead scoring and prediction explanations.
- Lead prioritisation and next-action recommendations.
- FastAPI prediction endpoint.
- Evaluation and input validation tests.

**Not implemented:**
- Frontend dashboard.
- Integration with a real coaching institute database.
- Evaluation using actual historical admission data.

## Repository

GitHub: https://github.com/santhiyam149-vs/leadiq

---

**LeadIQ – Making enquiry prioritisation smarter through machine learning.**
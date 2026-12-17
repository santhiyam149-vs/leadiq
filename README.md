# LeadIQ – AI-Powered Lead Scoring System

LeadIQ is a machine learning-based lead scoring system designed for coaching institutes.

It helps institutes identify which student enquiries are more likely to convert into admissions, so counsellors can contact the most promising students first.

The system gives every enquiry a score between 0 and 100, predicts whether the student is likely to join, explains the factors behind the prediction, assigns a priority level and suggests the next action.

LeadIQ provides a REST API and an interactive web dashboard.

## Key Features

- **Lead Scoring:** Gives each enquiry a score between 0 and 100 based on its predicted joining probability.
- **Joining Prediction:** Predicts whether an enquiry is likely to result in an admission (`Joined` or `Not Joined`).
- **Explainable Predictions:** Uses custom 5-feature Interventional Shapley calculations to explain which factors influenced the prediction. Shows up to three reliable reasons.
- **Lead Prioritisation:** Groups enquiries into High, Medium and Low priority.
- **Next Action Recommendation:** Suggests actions such as calling today, sending fee details or following up in three days.
- **REST API:** Provides predictions through FastAPI using the `POST /predict` endpoint.
- **Interactive Dashboard:** Allows users to enter enquiry details, view predictions and see sample enquiries sorted by score.
- **Input Validation:** Checks input values, rejects invalid categories and numbers outside the allowed range, and handles errors safely.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Models Compared | Logistic Regression, Random Forest, Extra Trees |
| Selected Model | Random Forest Classifier |
| API | FastAPI, Uvicorn |
| Input Validation | Pydantic |
| Frontend | HTML, CSS, JavaScript |
| Model Storage | Joblib |
| Automated Testing | Python unittest |
| Version Control | Git, GitHub |

## Dataset

LeadIQ uses a synthetic dataset containing 2,000 coaching institute enquiries.

The dataset is generated using `scripts/generate_dataset.py` and saved in `data/enquiries.csv`.

A fixed random seed (`42`) is used to make dataset generation reproducible.

Each record contains the following information:

| Feature | Values / Range | Description |
|---|---|---|
| Course | Data Science, Python, Web Development, Full Stack, AI, Machine Learning | Course selected by the student |
| Source | Instagram, Walk-in, Referral | How the student contacted the institute |
| Location | Mumbai, Navi Mumbai, Thane, Pune, Nashik, Other | Student's location |
| Response Time | 5–600 minutes | Time taken to respond to the enquiry |
| Follow-ups | 0–8 | Number of follow-up interactions |
| Outcome | Joined / Not Joined | Final admission outcome |

### Dataset Assumptions and Limitations

The dataset is generated for this project and does not contain real student information.

The following assumptions were used:

- Course, source and location are selected from predefined categories.
- Response times are generated uniformly between 5 and 600 minutes.
- Follow-up counts are generated uniformly between 0 and 8.
- Features are sampled independently.
- Outcomes are generated using a predefined joining-propensity formula with added random noise.

The outcome formula uses factors such as enquiry source, response time, follow-ups and other enquiry attributes. Follow-up benefits are capped after five follow-ups.

**Important limitations:**

- The generated data has a strong relationship between input features and outcomes. This makes it easier for a model to learn patterns than it would be with real admission data.
- The synthetic dataset has a joining rate of 40.15% (803 Joined and 1,197 Not Joined).
- Real coaching institutes may have different joining rates and enquiry patterns.
- Actual response times and follow-ups may depend on student behaviour and counsellor workflows.
- Factors such as fee affordability, demo attendance, counsellor performance and seasonal demand are not included.

Therefore, the reported model performance should not be treated as expected accuracy on real coaching institute data.

## Machine Learning Approach

LeadIQ compares three machine learning algorithms:

1. Logistic Regression
2. Random Forest
3. Extra Trees

All three models use a preprocessing pipeline built with Scikit-learn.

The pipeline handles:

- Missing numerical values using `SimpleImputer`.
- Numerical feature scaling using `StandardScaler`.
- Missing categorical values using `SimpleImputer`.
- Categorical encoding using `OneHotEncoder`.

### Model Selection

The three models are trained and compared using validation accuracy.

| Model | Validation Accuracy |
|---|---:|
| Random Forest | **96.00%** |
| Extra Trees | 94.67% |
| Logistic Regression | 94.33% |

Random Forest achieved the highest validation accuracy, so it was selected as the final model.

Only the selected Random Forest model is used to generate predictions through the API. Logistic Regression and Extra Trees are comparison models.

The Random Forest configuration includes:

- `n_estimators = 300`
- `max_depth = 12`
- `min_samples_split = 5`
- `min_samples_leaf = 2`
- `n_jobs = 1`

### Data Splitting

The 2,000 records are divided into three groups using stratified splitting with `random_state=42`.

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 70% | 1,400 |
| Validation | 15% | 300 |
| Testing | 15% | 300 |

- Training data is used to teach the models.
- Validation data is used to compare models and select the prediction threshold.
- Test data is kept separate and used for the final evaluation.

The `enquiry_id` and `outcome` columns are not used as input features during training.

### Prediction Threshold

The model calculates the probability that an enquiry will result in an admission.

A threshold of `0.50` is used to classify the enquiry:

- Probability of 0.50 or above: `Joined`
- Probability below 0.50: `Not Joined`

During development, the threshold was selected from a range of candidate values between 0.20 and 0.80.

Several thresholds achieved the same validation accuracy. When validation accuracy is tied, the selection rule prefers:

1. The threshold closest to 0.50.
2. The higher validation F1-score.
3. The larger threshold if the previous criteria are still tied.

The final threshold is 0.50.

The updated threshold reduced false positives on the test set but increased false negatives. Overall test accuracy remained unchanged.

### Prediction and Explainability

The prediction process works as follows:

1. The trained Random Forest model calculates the probability of an enquiry resulting in an admission.
2. This probability is converted into a score between 0 and 100.
3. The probability is compared with the saved threshold to predict `Joined` or `Not Joined`.
4. The system calculates the contribution of each of the five input features using Interventional Shapley attribution.
5. The most meaningful positive and negative contributions are displayed as explanations.

**How explanations are calculated:**

- The project uses a custom exact Shapley calculation across five input features.
- It uses a background sample of 40 training records, selected using source and outcome stratification.
- The background sample is saved inside `models/lead_scoring_model.pkl`.
- Validation and test data are not used to create this background sample.
- Features with an absolute contribution of at least 0.5 percentage points are considered for display.
- If fewer than three reliable reasons are available, the remaining slots are marked as unavailable.

The calculation uses a finite background sample and is implemented in our own code. It does not use the external SHAP library.

This helps users understand why the model gave a particular score.

**Performance improvement:**

The prediction process was also optimised.

| Version | Average Warm Request Time |
|---|---:|
| Earlier implementation (`n_jobs=-1`, counterfactual calls) | 871.9 ms |
| Updated prediction only (`n_jobs=1`) | 61.3 ms |
| Updated full scoring with explanations (`n_jobs=1`, batched Shapley) | 161.7 ms |

- `871.9 ms` was measured using the earlier implementation, which used `n_jobs=-1` and separate counterfactual explanation calls.
- `61.3 ms` and `161.7 ms` were measured using the updated implementation with `n_jobs=1` and batched Shapley calculations.
- These measurements are local warm-run benchmarks on the development machine, not guaranteed production latency.

## Lead Prioritisation

After calculating the lead score, LeadIQ assigns a priority level and recommends the next action.

| Lead Score | Priority | Recommended Action |
|---|---|---|
| 70–100 | High | Call today |
| 40–69 | Medium | Send fee details |
| 0–39 | Low | Follow up in 3 days |

These recommendations are based on predefined rules using the lead score.

- Scores 40–49 are classified as Medium priority.
- They can still be predicted as `Not Joined` because the prediction threshold is 0.50.
- Medium priority means they receive a softer follow-up action (`Send fee details`), not that the model predicts they will join.

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/santhiyam149-vs/leadiq.git
cd leadiq
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

For Windows:

```cmd
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the application

```bash
uvicorn app.main:app --reload
```

### 6. Open the application

- **Interactive Dashboard:** http://127.0.0.1:8000/dashboard
- **Swagger API Documentation:** http://127.0.0.1:8000/docs
- **API Health Check:** http://127.0.0.1:8000/

## Training, Evaluation and Testing

Run the following commands from the project root directory.

### Train the model

```bash
python -m scripts.train_model
```

### Evaluate the system

```bash
python -m scripts.evaluate_system
```

### Check the dataset

```bash
python -m scripts.check_dataset
```

### Test scoring

```bash
python -m scripts.test_scoring
```

### Test priority mapping

```bash
python -m scripts.test_priority
```

### Run automated tests

```bash
python -B -m unittest discover -s tests -v
```

The automated test suite contains 11 tests covering API behaviour, input validation, prediction consistency, priority mapping and Shapley explanations.

## API Documentation

### Prediction Endpoint

**Method:** `POST`

**Endpoint:** `/predict`

The endpoint accepts enquiry details and returns a lead score, joining probability, prediction, priority, reasons and recommended next action.

### Input Requirements

| Field | Allowed Values |
|---|---|
| Course | AI, Data Science, Full Stack, Machine Learning, Python, Web Development |
| Source | Instagram, Referral, Walk-in |
| Location | Mumbai, Nashik, Navi Mumbai, Other, Pune, Thane |
| Response Time | Integer between 5 and 600 |
| Follow-ups | Integer between 0 and 8 |

Invalid categories and values outside the allowed ranges are rejected.

Boolean values are also rejected where integers are expected.

### Example Request

```json
{
  "course": "Data Science",
  "source": "Referral",
  "location": "Mumbai",
  "response_time_minutes": 20,
  "follow_ups": 4
}
```

### Example Response

```json
{
  "lead_score": 98,
  "joining_probability": 0.9767,
  "prediction": "Joined",
  "priority": "High",
  "reasons": [
    {
      "feature": "response_time_minutes",
      "type": "positive",
      "explanation": "Response time of 20 minutes increased the predicted joining probability by approximately 23.0 percentage points compared with the training baseline."
    },
    {
      "feature": "source",
      "type": "positive",
      "explanation": "Referral enquiry source increased the predicted joining probability by approximately 22.4 percentage points compared with the training baseline."
    },
    {
      "feature": "follow_ups",
      "type": "positive",
      "explanation": "4 follow-ups increased the predicted joining probability by approximately 8.4 percentage points compared with the training baseline."
    }
  ],
  "next_action": "Call today"
}
```

*The example response is illustrative. Actual predictions and explanations depend on the input and trained model.*

## Model Evaluation

The selected Random Forest model was evaluated using a separate test dataset containing 300 synthetic enquiries.

The final evaluation uses a prediction threshold of 0.50.

### Test Set Results

| Metric | Previous Threshold (0.41) | Current Threshold (0.50) |
|---|---:|---:|
| Accuracy | 92.33% | **92.33%** |
| Precision | 88.28% | **90.83%** |
| Recall | 93.39% | **90.08%** |
| F1-score | 90.76% | **90.46%** |

### Current Confusion Matrix

| | Predicted Not Joined | Predicted Joined |
|---|---:|---:|
| Actual Not Joined | 168 | 11 |
| Actual Joined | 12 | 109 |

### Understanding the Results

- **Accuracy:** Percentage of all enquiries predicted correctly.
- **Precision:** Out of all enquiries predicted as Joined, how many actually belong to the Joined category.
- **Recall:** Out of all actual Joined enquiries, how many were correctly identified.
- **F1-score:** A combined measure of precision and recall.

The model achieved 92.33% accuracy on the held-out test set.

The validation accuracy was 96.00%. These are different results because the validation and test datasets contain different records.

The high accuracy is partly due to the strong patterns used to generate the synthetic outcomes. Performance on real coaching institute data may be different.

### 20-Case System Evaluation

The project also includes an evaluation report containing 20 cases sampled from the held-out test set.

| Metric | Previous Threshold (0.41) | Current Threshold (0.50) |
|---|---:|---:|
| Accuracy | 90.00% (18/20) | 90.00% (18/20) |
| Precision | 81.82% (9/11) | 88.89% (8/9) |
| Recall | 100.00% (9/9) | 88.89% (8/9) |
| F1-score | 90.00% | 88.89% |

These 20 cases are part of the 300-record test set. They are an additional system check, not an independent evaluation dataset.

Detailed results are available in:

- `reports/model_evaluation.txt`
- `reports/system_evaluation.txt`
- `reports/evaluation_test_cases.csv`

### Cost Estimation

LeadIQ uses a locally loaded Scikit-learn model. It does not use a paid LLM or an external AI prediction API.

- External AI API cost per 100 requests: **$0**
- Hosting, server compute and infrastructure costs are not included.

The actual operating cost will depend on the hosting environment.

## Project Structure

```text
leadiq/
│
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── scoring.py
│   └── static/
│       └── index.html
│
├── data/
│   └── enquiries.csv
│
├── models/
│   └── lead_scoring_model.pkl
│
├── reports/
│   ├── evaluation_test_cases.csv
│   ├── model_evaluation.txt
│   └── system_evaluation.txt
│
├── scripts/
│   ├── check_dataset.py
│   ├── evaluate_system.py
│   ├── generate_dataset.py
│   ├── test_priority.py
│   ├── test_scoring.py
│   └── train_model.py
│
├── tests/
│   ├── __init__.py
│   └── test_leadiq.py
│
├── requirements.txt
└── README.md
```

## Project Status

### Implemented

- Generation and validation of 2,000 synthetic enquiry records.
- Training and comparison of Logistic Regression, Random Forest and Extra Trees.
- Selection of Random Forest using validation results.
- Prediction threshold selection using validation data.
- Conversion prediction and lead scoring from 0 to 100.
- Explainable predictions using custom 5-feature Interventional Shapley calculations.
- High, Medium and Low lead prioritisation.
- Rule-based next-action recommendations.
- FastAPI REST API with input validation and error handling.
- Interactive web dashboard with live predictions.
- Sample enquiries sorted by lead score.
- Automated tests for API validation, scoring and explanations.
- Model evaluation reports and 20-case system evaluation.

### Not Implemented

- Database or SQLite storage for enquiries. Predictions are currently stateless.
- Integration with a real coaching institute CRM.
- Integration with historical admission records.
- Testing and recalibration using real student enquiry data.

## Future Improvements

- Connect LeadIQ to a coaching institute's CRM.
- Train and evaluate the model using real or anonymised historical enquiry data.
- Include additional factors such as demo attendance, fee affordability and counsellor interactions.
- Add database storage to maintain enquiry history.
- Improve recommendations using feedback from counsellors.

## Repository

**GitHub:** https://github.com/santhiyam149-vs/leadiq

---

**LeadIQ – Making enquiry prioritisation smarter through machine learning.**
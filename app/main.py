
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.scoring import score_enquiry


# Create FastAPI application
app = FastAPI(
    title="LeadIQ API",
    description="AI-powered coaching enquiry lead scoring system",
    version="1.0.0"
)


# Input schema
class EnquiryRequest(BaseModel):

    course: str
    source: str
    location: str

    response_time_minutes: int = Field(gt=0)
    follow_ups: int = Field(ge=0)


# Output schema
class ReasonResponse(BaseModel):
    feature: str | None
    type: str
    explanation: str


class PredictionResponse(BaseModel):

    lead_score: int
    joining_probability: float
    prediction: str
    priority: str
    reasons: list[ReasonResponse]
    next_action: str


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to LeadIQ API",
        "status": "Running"
    }


# Lead prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
def predict_enquiry(enquiry: EnquiryRequest):

    try:

        # Convert request into dictionary
        enquiry_data = enquiry.model_dump()

        # Generate prediction using scoring engine
        result = score_enquiry(enquiry_data)

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the enquiry."
        )

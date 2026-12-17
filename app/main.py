
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StrictInt

from app.scoring import score_enquiry

logger = logging.getLogger("leadiq.api")

app = FastAPI(
    title="LeadIQ API",
    description="AI-powered coaching enquiry lead scoring system",
    version="1.0.0"
)


class EnquiryRequest(BaseModel):
    course: str
    source: str
    location: str
    response_time_minutes: StrictInt = Field(ge=5, le=600)
    follow_ups: StrictInt = Field(ge=0, le=8)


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


@app.get("/")
def home():
    return {
        "message": "Welcome to LeadIQ API",
        "status": "Running"
    }


@app.get("/dashboard")
def dashboard():
    html_file = Path(__file__).parent / "static" / "index.html"
    if not html_file.exists():
        logger.error("Dashboard HTML file not found at %s", html_file)
        raise HTTPException(
            status_code=404,
            detail="Dashboard page is unavailable."
        )
    return FileResponse(html_file)


@app.post("/predict", response_model=PredictionResponse)
def predict_enquiry(enquiry: EnquiryRequest):
    try:
        enquiry_data = enquiry.model_dump()
        result = score_enquiry(enquiry_data)
        return result

    except ValueError as error:
        logger.warning("Enquiry validation error: %s", error)
        raise HTTPException(status_code=400, detail=str(error))

    except Exception:
        logger.exception("Unhandled error while processing enquiry")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred while processing the enquiry."
        )


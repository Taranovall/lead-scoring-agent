from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field


class Lead(BaseModel):
    id: str
    name: str
    company: str = ""
    email: str
    source: str
    message: str
    created_at: datetime


class LLMDecision(BaseModel):
    """Schema the model is asked to fill.

    Kept loose on purpose (some providers reject regex/length constraints in
    structured-output schemas). The strict checks live in LeadScore.
    """

    category: str = Field(description="Exactly one of the allowed category names.")
    score: int = Field(description="Lead priority from 1 (no value) to 5 (contact now).")
    reason: str = Field(description="One short sentence (max 200 chars) explaining the score.")
    confidence: float = Field(description="How sure you are, from 0.0 to 1.0.")


class LeadScore(BaseModel):
    """Final, validated result for one lead, as written to the output file."""

    lead_id: str
    category: str
    score: Annotated[int, Field(ge=1, le=5)]
    reason: str = Field(max_length=200, pattern=r"^[^\r\n]*$")
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    needs_review: bool = False

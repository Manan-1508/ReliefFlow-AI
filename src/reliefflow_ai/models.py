from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


UrgencyBand = Literal["low", "medium", "high"]
Category = Literal["medical", "rescue", "food_water", "shelter", "infrastructure", "other"]


class MessageRequest(BaseModel):
    text: str = Field(..., min_length=6, max_length=1200)
    source: str = "anonymous"
    latitude: float | None = None
    longitude: float | None = None


class BatchRequest(BaseModel):
    messages: list[MessageRequest] = Field(..., min_length=1, max_length=100)


class TriageResult(BaseModel):
    text: str
    source: str
    category: Category
    urgency_score: float = Field(..., ge=0, le=100)
    urgency_band: UrgencyBand
    confidence: float = Field(..., ge=0, le=1)
    suggested_action: str
    rationale: str
    cluster_id: int = -1


class ClusterSummary(BaseModel):
    cluster_id: int
    count: int
    representative_text: str


class BatchResponse(BaseModel):
    queue: list[TriageResult]
    clusters: list[ClusterSummary]

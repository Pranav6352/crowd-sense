"""Public contract for the fixed-question Smart Insights feature."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

QuestionId = Literal["least_crowded", "fastest", "wait_or_board", "why_selected"]


class InsightQuestion(BaseModel):
    id: QuestionId
    label: str


class InsightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    context_id: str = Field(min_length=24, max_length=128)
    question_id: QuestionId
    selected_journey_id: str = Field(min_length=1, max_length=512)
    board_stop_name: str | None = Field(default=None, max_length=512)


class InsightResponse(BaseModel):
    question_id: QuestionId
    answer: str
    mode: Literal["route_data", "openai"]
    note: str = "Based on the returned journey estimates, not verified live passenger counts."

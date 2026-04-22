"""Pydantic schemas for AI Memory Extractor results."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


PriorityLevel = Literal["Low", "Medium", "High", "Critical"]


class ExtractionResult(BaseModel):
    """Structured result returned by the extraction pipeline."""

    title: str = Field(
        ...,
        min_length=1,
        max_length=120,
        description="A short, clear title that captures the main topic.",
    )
    summary: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="A concise summary of the most important information.",
    )
    key_points: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Meaningful takeaways supported by the input text.",
    )
    action_items: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Realistic next steps only when supported by the input text.",
    )
    priority: PriorityLevel = Field(
        ...,
        description="Urgency level inferred from risk, deadlines, severity, or importance.",
    )
    tags: list[str] = Field(
        default_factory=list,
        max_length=10,
        description="Short topic labels derived from the input text.",
    )

    @field_validator("title", "summary", mode="before")
    @classmethod
    def strip_text_fields(cls, value: object) -> object:
        """Trim surrounding whitespace from core text fields."""
        if isinstance(value, str):
            return value.strip()
        return value

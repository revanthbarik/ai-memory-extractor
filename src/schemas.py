"""Pydantic schemas for AI Memory Extractor results."""

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


PriorityLevel = Literal["Low", "Medium", "High", "Critical"]
SourceType = Literal["text", "txt_file", "manual"]
MemoryType = Literal["meeting", "task", "idea", "decision", "note", "general"]
TaskStatus = Literal["open", "completed"]


def _generate_memory_id() -> str:
    """Generate a stable identifier for a memory record."""
    return str(uuid4())


def _iso_now() -> str:
    """Return the current UTC time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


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


class MemoryRecord(ExtractionResult):
    """Stored memory record with metadata for retrieval and management."""

    id: str = Field(
        default_factory=_generate_memory_id,
        description="Unique identifier for the stored memory.",
    )
    created_at: str = Field(
        default_factory=_iso_now,
        description="Creation timestamp in ISO format.",
    )
    updated_at: str = Field(
        default_factory=_iso_now,
        description="Last updated timestamp in ISO format.",
    )
    source_type: SourceType = Field(
        default="manual",
        description="How the memory was created.",
    )
    memory_type: MemoryType = Field(
        default="general",
        description="Simple category used for filtering and ranking.",
    )

    @field_validator("id", "created_at", "updated_at", mode="before")
    @classmethod
    def fill_missing_metadata(cls, value: object, info: object) -> object:
        """Backfill missing metadata for older stored records."""
        field_name = getattr(info, "field_name", "")
        if isinstance(value, str) and value.strip():
            return value.strip()

        if field_name == "id":
            return _generate_memory_id()

        return _iso_now()

    @model_validator(mode="after")
    def ensure_updated_at(self) -> "MemoryRecord":
        """Keep updated_at aligned with created_at when old data is missing it."""
        if not self.updated_at:
            self.updated_at = self.created_at
        return self


class RetrievalFilters(BaseModel):
    """Optional filters applied before ranking memories."""

    tags: list[str] = Field(default_factory=list)
    priority: PriorityLevel | None = None
    memory_type: MemoryType | None = None
    source_type: SourceType | None = None


class ScoredMemory(BaseModel):
    """Memory plus score breakdown for hybrid retrieval."""

    record: MemoryRecord
    semantic_similarity: float
    keyword_score: float
    priority_score: float
    recency_score: float
    final_score: float


class ActionTask(BaseModel):
    """Lightweight tracked task derived from extracted action items."""

    id: str = Field(
        default_factory=_generate_memory_id,
        description="Unique identifier for the stored task item.",
    )
    memory_id: str = Field(
        ...,
        description="Identifier of the memory this task belongs to.",
    )
    task: str = Field(
        ...,
        min_length=1,
        description="The task text extracted from the memory.",
    )
    owner: str = Field(
        default="unknown",
        description="The task owner when one can be identified safely.",
    )
    status: TaskStatus = Field(
        default="open",
        description="Simple task status for lightweight tracking.",
    )

    @field_validator("task", "owner", mode="before")
    @classmethod
    def strip_task_fields(cls, value: object) -> object:
        """Trim user-facing task text fields."""
        if isinstance(value, str):
            return value.strip()
        return value

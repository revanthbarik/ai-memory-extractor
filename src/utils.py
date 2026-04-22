"""Utility helpers for cleaning text, parsing JSON, and saving output."""

from __future__ import annotations

import json
from pathlib import Path

from .schemas import ExtractionResult


OUTPUT_PATH = Path(__file__).resolve().parents[1] / "outputs" / "extracted_result.json"


def clean_input_text(raw_text: str) -> str:
    """Normalize whitespace and trim the input text."""
    cleaned_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    return "\n".join(cleaned_lines).strip()


def save_extraction_result(result: ExtractionResult, output_path: Path = OUTPUT_PATH) -> None:
    """Save the validated extraction result as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(), encoding="utf-8")


def parse_model_json(response_text: str) -> dict[str, object] | None:
    """Attempt to recover a JSON object from noisy model output."""
    start_index = response_text.find("{")
    end_index = response_text.rfind("}")

    if start_index == -1 or end_index == -1 or start_index >= end_index:
        return None

    candidate_json = response_text[start_index : end_index + 1]

    try:
        data = json.loads(candidate_json)
    except json.JSONDecodeError:
        return None

    if not isinstance(data, dict):
        return None

    return data


def build_fallback_result(raw_text: str) -> ExtractionResult:
    """Return a safe fallback result when extraction or parsing fails."""
    cleaned_text = clean_input_text(raw_text)
    preview = cleaned_text[:120].strip() if cleaned_text else "Untitled Input"

    return ExtractionResult(
        title=preview or "Untitled Input",
        summary="Unable to extract structured insights reliably. Please review the input text or try again.",
        key_points=["Original text was received, but the structured extraction was unavailable."],
        action_items=[],
        priority="Low",
        tags=["unprocessed"],
    )

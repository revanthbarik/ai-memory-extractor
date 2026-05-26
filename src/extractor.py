"""Core extraction logic for converting raw text into structured insights."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from .prompts import SYSTEM_PROMPT, build_user_prompt
from .schemas import ExtractionResult
from .utils import (
    build_context_block,
    build_fallback_result,
    clean_input_text,
    parse_model_json,
    retrieve_relevant_records,
    save_extraction_result,
    store_record_embedding,
)


def load_environment() -> None:
    """Load environment variables from a local .env file when available."""
    project_root = Path(__file__).resolve().parents[1]
    env_path = project_root / ".env"
    print(f"[AI Memory Extractor] current_working_directory: {Path.cwd()}")
    print(f"[AI Memory Extractor] env_path: {env_path}")
    load_dotenv(dotenv_path=env_path, override=True)


def get_openai_api_key() -> str | None:
    """Fetch the OpenAI API key from environment variables."""
    load_environment()
    api_key = os.getenv("OPENAI_API_KEY")
    print(f"[AI Memory Extractor] openai_api_key_found: {bool(api_key)}")
    return api_key


def _debug_log(label: str, value: object) -> None:
    """Print simple debug output for the extraction flow."""
    print(f"[AI Memory Extractor] {label}: {value}")


def _save_and_return_fallback(raw_text: str, reason: str) -> ExtractionResult:
    """Save a fallback result and log why it was used."""
    _debug_log("fallback_triggered", reason)
    return build_fallback_result(raw_text)


def _build_input_guidance_result(raw_text: str) -> ExtractionResult:
    """Return a clear guidance result for non-meeting or too-short input."""
    return ExtractionResult(
        title="Input Needs More Team Context",
        summary="Please provide meeting notes, standup updates, project updates, or team discussion text so the extractor can identify meaningful insights and action items.",
        key_points=[
            "This extractor is designed for meeting notes, team updates, and project discussions.",
            "Short or non-work text does not provide enough context for useful extraction.",
        ],
        action_items=[],
        priority="Low",
        tags=["input-guidance"],
    )


def _is_relevant_team_update(text: str) -> bool:
    """Apply a lightweight rule-based guard for team and meeting text."""
    lowered_text = text.lower()
    keywords = (
        "meeting",
        "standup",
        "update",
        "team",
        "project",
        "task",
        "action item",
        "blocked",
        "deadline",
        "owner",
        "follow up",
        "discussion",
        "notes",
        "status",
        "client",
        "sprint",
    )
    return len(lowered_text) >= 40 and any(keyword in lowered_text for keyword in keywords)


def extract_structured_insights(
    raw_text: str,
    source_type: str = "manual",
    memory_type: str = "meeting",
) -> ExtractionResult:
    """Extract validated structured insights from raw text.

    If the API call, JSON parsing, or schema validation fails, this function
    returns a safe fallback result instead of raising an exception.
    """
    cleaned_text = clean_input_text(raw_text)
    _debug_log("cleaned_input_text", cleaned_text)

    if not cleaned_text:
        return _save_and_return_fallback(raw_text, "Input text was empty after cleaning.")
    if not _is_relevant_team_update(cleaned_text):
        _debug_log("input_guard", "Input did not look like meeting notes or a team update.")
        return _build_input_guidance_result(cleaned_text)

    api_key = get_openai_api_key()
    if not api_key:
        return _save_and_return_fallback(cleaned_text, "OPENAI_API_KEY is missing.")

    previous_records = retrieve_relevant_records(cleaned_text, k=3)
    _debug_log("retrieved_relevant_records_count", len(previous_records))
    previous_context = build_context_block(previous_records)
    prompt_text = build_user_prompt(
        "\n".join(
            [
                "Current Input:",
                cleaned_text,
                "",
                "Previous Relevant Context:",
                previous_context,
            ]
        )
    )

    client = OpenAI(api_key=api_key)

    try:
        completion = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
            ],
            response_format=ExtractionResult,
        )
        message = completion.choices[0].message
        response_text = message.content or ""
        _debug_log("raw_model_response", response_text)

        parsed_result = message.parsed
        if parsed_result is not None:
            _debug_log("parsed_json_result", parsed_result.model_dump())
            saved_memory = save_extraction_result(
                parsed_result,
                source_type=source_type,
                memory_type=memory_type,
            )
            store_record_embedding(saved_memory)
            return parsed_result

        parsed_data = parse_model_json(response_text)
        _debug_log("parsed_json_result", parsed_data)

        if parsed_data is None:
            return _save_and_return_fallback(
                cleaned_text,
                "Model response did not contain valid JSON.",
            )

        result = ExtractionResult.model_validate(parsed_data)
        saved_memory = save_extraction_result(
            result,
            source_type=source_type,
            memory_type=memory_type,
        )
        store_record_embedding(saved_memory)
        return result
    except ValidationError as error:
        _debug_log("validation_error", error)
        return _save_and_return_fallback(
            cleaned_text,
            "Model output failed ExtractionResult validation.",
        )
    except Exception as error:
        _debug_log("runtime_error", error)
        return _save_and_return_fallback(
            cleaned_text,
            "OpenAI request or response handling failed.",
        )

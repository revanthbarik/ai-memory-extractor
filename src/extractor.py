"""Core extraction logic for converting raw text into structured insights."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from .prompts import SYSTEM_PROMPT, build_user_prompt
from .schemas import ExtractionResult
from .utils import build_fallback_result, clean_input_text, parse_model_json, save_extraction_result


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
    fallback_result = build_fallback_result(raw_text)
    save_extraction_result(fallback_result)
    return fallback_result


def extract_structured_insights(raw_text: str) -> ExtractionResult:
    """Extract validated structured insights from raw text.

    If the API call, JSON parsing, or schema validation fails, this function
    returns a safe fallback result instead of raising an exception.
    """
    cleaned_text = clean_input_text(raw_text)
    _debug_log("cleaned_input_text", cleaned_text)

    if not cleaned_text:
        return _save_and_return_fallback(raw_text, "Input text was empty after cleaning.")

    api_key = get_openai_api_key()
    if not api_key:
        return _save_and_return_fallback(cleaned_text, "OPENAI_API_KEY is missing.")

    client = OpenAI(api_key=api_key)

    try:
        completion = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(cleaned_text)},
            ],
            response_format=ExtractionResult,
        )
        message = completion.choices[0].message
        response_text = message.content or ""
        _debug_log("raw_model_response", response_text)

        parsed_result = message.parsed
        if parsed_result is not None:
            _debug_log("parsed_json_result", parsed_result.model_dump())
            save_extraction_result(parsed_result)
            return parsed_result

        parsed_data = parse_model_json(response_text)
        _debug_log("parsed_json_result", parsed_data)

        if parsed_data is None:
            return _save_and_return_fallback(
                cleaned_text,
                "Model response did not contain valid JSON.",
            )

        result = ExtractionResult.model_validate(parsed_data)
        save_extraction_result(result)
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

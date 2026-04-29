"""Utility helpers for cleaning text, parsing JSON, and saving output."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .schemas import ExtractionResult


OUTPUT_PATH = Path(__file__).resolve().parents[1] / "outputs" / "extracted_result.json"
EMBEDDINGS_PATH = Path(__file__).resolve().parents[1] / "outputs" / "record_embeddings.json"
SIMILARITY_THRESHOLD = 0.45


def clean_input_text(raw_text: str) -> str:
    """Normalize whitespace and trim the input text."""
    cleaned_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    return "\n".join(cleaned_lines).strip()


def save_extraction_result(result: ExtractionResult, output_path: Path = OUTPUT_PATH) -> None:
    """Save the validated extraction result as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(), encoding="utf-8")


def get_embedding(text: str) -> list[float] | None:
    """Generate an embedding for a piece of text."""
    cleaned_text = clean_input_text(text)
    if not cleaned_text:
        return None

    env_path = Path(__file__).resolve().parents[1] / ".env"
    load_dotenv(dotenv_path=env_path, override=True)
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        return None

    try:
        client = OpenAI(api_key=api_key)
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=cleaned_text,
        )
        return response.data[0].embedding
    except Exception:
        return None


def store_record_embedding(result: ExtractionResult) -> None:
    """Store an embedding and record payload for later retrieval."""
    record_text = _build_record_text(result)
    embedding = get_embedding(record_text)

    if embedding is None:
        return

    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    stored_items = _load_embedding_store()
    stored_items.append(
        {
            "record": result.model_dump(),
            "embedding": embedding,
        }
    )
    EMBEDDINGS_PATH.write_text(json.dumps(stored_items), encoding="utf-8")


def retrieve_relevant_records(query: str, k: int = 3) -> list[dict[str, object]]:
    """Return the top matching stored records for a query."""
    query_embedding = get_embedding(query)
    if query_embedding is None:
        return []

    stored_items = _load_embedding_store()
    scored_records: list[tuple[float, dict[str, object]]] = []

    for item in stored_items:
        record = item.get("record")
        embedding = item.get("embedding")

        if not isinstance(record, dict) or not isinstance(embedding, list):
            continue

        similarity = _cosine_similarity(query_embedding, embedding)
        if similarity >= SIMILARITY_THRESHOLD:
            scored_records.append((similarity, record))

    scored_records.sort(key=lambda item: item[0], reverse=True)
    return [record for score, record in scored_records[:k]]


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


def format_previous_context(records: list[dict[str, object]]) -> str:
    """Format retrieved records for prompt injection."""
    if not records:
        return "None."

    blocks: list[str] = []
    for index, record in enumerate(records, start=1):
        title = str(record.get("title", "Untitled"))
        summary = str(record.get("summary", ""))
        key_points = record.get("key_points", [])
        action_items = record.get("action_items", [])
        decisions = record.get("decisions", [])
        owners = record.get("owners", [])
        tags = record.get("tags", [])

        lines = [
            f"Record {index}",
            f"Title: {title}",
        ]

        if summary:
            lines.append(f"Summary: {summary}")
        if isinstance(key_points, list) and key_points:
            lines.append(f"Key Points: {'; '.join(str(item) for item in key_points)}")
        if isinstance(decisions, list) and decisions:
            lines.append(f"Decisions: {'; '.join(str(item) for item in decisions)}")
        if isinstance(action_items, list) and action_items:
            lines.append(f"Action Items: {'; '.join(str(item) for item in action_items)}")
        if isinstance(owners, list) and owners:
            lines.append(f"Owners: {'; '.join(str(item) for item in owners)}")
        if isinstance(tags, list) and tags:
            lines.append(f"Tags: {', '.join(str(item) for item in tags)}")

        blocks.append(
            "\n".join(lines)
        )

    return "\n\n".join(blocks)


def _load_embedding_store() -> list[dict[str, object]]:
    """Load the stored embedding index from disk."""
    if not EMBEDDINGS_PATH.exists():
        return []

    try:
        data = json.loads(EMBEDDINGS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []

    return data if isinstance(data, list) else []


def _build_record_text(result: ExtractionResult) -> str:
    """Build the text used to embed a stored record."""
    parts = [
        result.title,
        result.summary,
        " ".join(result.key_points),
        " ".join(result.action_items),
        " ".join(result.tags),
    ]
    return clean_input_text("\n".join(part for part in parts if part))


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    if len(left) != len(right) or not left or not right:
        return 0.0

    dot_product = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))

    if left_norm == 0 or right_norm == 0:
        return 0.0

    return dot_product / (left_norm * right_norm)

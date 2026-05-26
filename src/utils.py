"""Utility helpers for cleaning text, storage, tasks, and retrieval."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from .schemas import ActionTask, ExtractionResult, MemoryRecord, RetrievalFilters, ScoredMemory


OUTPUT_PATH = Path(__file__).resolve().parents[1] / "outputs" / "extracted_result.json"
EMBEDDINGS_PATH = Path(__file__).resolve().parents[1] / "outputs" / "record_embeddings.json"
DB_PATH = Path(__file__).resolve().parents[1] / "outputs" / "memory_store.db"
FINAL_SCORE_THRESHOLD = 0.22
PRIORITY_WEIGHTS = {
    "Low": 0.25,
    "Medium": 0.6,
    "High": 0.9,
    "Critical": 1.0,
}
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "still",
    "the",
    "their",
    "them",
    "these",
    "this",
    "to",
    "up",
    "was",
    "were",
    "with",
}


def clean_input_text(raw_text: str) -> str:
    """Normalize whitespace and trim the input text."""
    cleaned_lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    return "\n".join(cleaned_lines).strip()


def load_memory_records(output_path: Path = OUTPUT_PATH) -> list[MemoryRecord]:
    """Load stored memories from SQLite and keep JSON compatibility in sync."""
    with _get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, title, summary, key_points, action_items, priority, tags,
                   source_type, memory_type, created_at, updated_at
            FROM memories
            ORDER BY updated_at DESC
            """
        ).fetchall()

    memories = [_memory_from_row(row) for row in rows]
    if memories:
        _sync_sqlite_to_json(memories, output_path)
        return memories

    return _load_memory_records_from_json(output_path)


def save_memory_records(memories: list[MemoryRecord], output_path: Path = OUTPUT_PATH) -> None:
    """Replace the stored memory set and mirror it back to JSON."""
    with _get_connection() as connection:
        connection.execute("DELETE FROM tasks")
        connection.execute("DELETE FROM memories")
        for memory in memories:
            _upsert_memory(connection, memory)
            _save_tasks_for_memory(connection, memory)
        connection.commit()

    _sync_sqlite_to_json(memories, output_path)


def save_extraction_result(
    result: ExtractionResult | MemoryRecord,
    output_path: Path = OUTPUT_PATH,
    source_type: str = "manual",
    memory_type: str | None = None,
) -> MemoryRecord:
    """Persist a validated extraction result to SQLite and JSON."""
    memory = _coerce_to_memory_record(
        result,
        source_type=source_type,
        memory_type=memory_type,
    )
    with _get_connection() as connection:
        _upsert_memory(connection, memory)
        _save_tasks_for_memory(connection, memory)
        connection.commit()

    _sync_sqlite_to_json(output_path=output_path)
    return memory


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


def store_record_embedding(result: ExtractionResult | MemoryRecord) -> None:
    """Store or update the embedding entry for a memory in both stores."""
    memory = _coerce_to_memory_record(result)
    embedding = get_embedding(_build_record_text(memory))

    if embedding is None:
        return

    with _get_connection() as connection:
        connection.execute(
            "UPDATE memories SET embedding = ? WHERE id = ?",
            (json.dumps(embedding), memory.id),
        )
        connection.commit()

    stored_items = _load_embedding_store()
    updated_items: list[dict[str, object]] = []
    replaced = False

    for item in stored_items:
        if item.get("memory_id") == memory.id:
            updated_items.append(
                {
                    "memory_id": memory.id,
                    "record": memory.model_dump(),
                    "embedding": embedding,
                }
            )
            replaced = True
        else:
            updated_items.append(item)

    if not replaced:
        updated_items.append(
            {
                "memory_id": memory.id,
                "record": memory.model_dump(),
                "embedding": embedding,
            }
        )

    _write_embedding_store(updated_items)


def retrieve_relevant_records(
    query: str,
    k: int = 3,
    filters: RetrievalFilters | dict[str, object] | None = None,
    include_scores: bool = False,
) -> list[dict[str, object]]:
    """Retrieve memories with hybrid semantic and keyword ranking."""
    normalized_filters = _normalize_filters(filters)
    query_embedding = get_embedding(query)
    query_tokens = _tokenize_for_search(query)

    if not query_tokens and query_embedding is None:
        return []

    scored_memories: list[ScoredMemory] = []

    with _get_connection() as connection:
        rows = connection.execute(
            """
            SELECT id, title, summary, key_points, action_items, priority, tags,
                   embedding, source_type, memory_type, created_at, updated_at
            FROM memories
            """
        ).fetchall()

    for row in rows:
        record = _memory_from_row(row)
        if not _is_usable_memory(record):
            continue
        if not _matches_filters(record, normalized_filters):
            continue

        embedding = _parse_embedding_value(row["embedding"])
        semantic_score = 0.0
        if query_embedding is not None and embedding is not None:
            semantic_score = _cosine_similarity(query_embedding, embedding)

        # Blend semantic similarity with keyword overlap for more reliable follow-ups.
        keyword_score = _compute_keyword_score(query_tokens, record)
        priority_score = _compute_priority_score(record.priority)
        recency_score = _compute_recency_score(record.updated_at)
        final_score = (
            semantic_score * 0.65
            + keyword_score * 0.25
            + priority_score * 0.05
            + recency_score * 0.05
        )

        if final_score < FINAL_SCORE_THRESHOLD:
            continue

        scored_memories.append(
            ScoredMemory(
                record=record,
                semantic_similarity=semantic_score,
                keyword_score=keyword_score,
                priority_score=priority_score,
                recency_score=recency_score,
                final_score=final_score,
            )
        )

    scored_memories.sort(key=lambda item: item.final_score, reverse=True)
    top_results = scored_memories[:k]

    if include_scores:
        return [item.model_dump() for item in top_results]

    return [item.record.model_dump() for item in top_results]


def search_memories(
    keyword: str = "",
    filters: RetrievalFilters | dict[str, object] | None = None,
) -> list[MemoryRecord]:
    """Search stored memories by keyword with optional metadata filters."""
    normalized_filters = _normalize_filters(filters)
    lowered_keyword = keyword.strip().lower()
    results: list[MemoryRecord] = []

    for memory in load_memory_records():
        if not _is_usable_memory(memory):
            continue
        if not _matches_filters(memory, normalized_filters):
            continue
        if lowered_keyword and lowered_keyword not in _build_search_text(memory).lower():
            continue
        results.append(memory)

    results.sort(key=lambda memory: memory.updated_at, reverse=True)
    return results


def list_action_tasks(
    status: str = "All",
    keyword: str = "",
    filters: RetrievalFilters | dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """Return stored tasks joined with their parent memory metadata."""
    normalized_filters = _normalize_filters(filters)
    lowered_keyword = keyword.strip().lower()
    results: list[dict[str, object]] = []

    with _get_connection() as connection:
        rows = connection.execute(
            """
            SELECT t.id, t.memory_id, t.task, t.owner, t.status,
                   m.title, m.priority, m.tags, m.memory_type, m.source_type, m.updated_at
            FROM tasks t
            JOIN memories m ON m.id = t.memory_id
            ORDER BY m.updated_at DESC, t.task ASC
            """
        ).fetchall()

    for row in rows:
        memory = MemoryRecord.model_validate(
            {
                "id": row["memory_id"],
                "title": row["title"],
                "summary": row["title"],
                "key_points": [],
                "action_items": [],
                "priority": row["priority"],
                "tags": _parse_json_list(row["tags"]),
                "source_type": row["source_type"],
                "memory_type": row["memory_type"],
                "created_at": row["updated_at"],
                "updated_at": row["updated_at"],
            }
        )
        if not _is_usable_memory(memory):
            continue
        if not _matches_filters(memory, normalized_filters):
            continue
        if status != "All" and row["status"] != status.lower():
            continue
        searchable_text = " ".join([row["task"], row["owner"], row["title"]]).lower()
        if lowered_keyword and lowered_keyword not in searchable_text:
            continue
        results.append(
            {
                "id": row["id"],
                "memory_id": row["memory_id"],
                "task": row["task"],
                "owner": row["owner"],
                "status": row["status"],
                "memory_title": row["title"],
                "priority": row["priority"],
                "tags": _parse_json_list(row["tags"]),
            }
        )

    return results


def update_memory(
    memory_id: str,
    tags: list[str] | None = None,
    priority: str | None = None,
    output_path: Path = OUTPUT_PATH,
) -> bool:
    """Update editable memory fields safely."""
    with _get_connection() as connection:
        row = connection.execute(
            """
            SELECT id, title, summary, key_points, action_items, priority, tags,
                   source_type, memory_type, created_at, updated_at
            FROM memories
            WHERE id = ?
            """,
            (memory_id,),
        ).fetchone()

        if row is None:
            return False

        memory = _memory_from_row(row)
        if tags is not None:
            memory.tags = [tag.strip() for tag in tags if tag.strip()]
        if priority is not None:
            memory.priority = priority  # type: ignore[assignment]
        memory.updated_at = _iso_now()

        _upsert_memory(connection, memory)
        connection.commit()

    _sync_sqlite_to_json(output_path=output_path)
    store_record_embedding(memory)
    return True


def update_task_status(task_id: str, status: str) -> bool:
    """Update the status of a lightweight tracked task."""
    if status not in {"open", "completed"}:
        return False

    with _get_connection() as connection:
        row = connection.execute(
            "SELECT memory_id FROM tasks WHERE id = ?",
            (task_id,),
        ).fetchone()

        if row is None:
            return False

        connection.execute(
            "UPDATE tasks SET status = ? WHERE id = ?",
            (status, task_id),
        )
        connection.execute(
            "UPDATE memories SET updated_at = ? WHERE id = ?",
            (_iso_now(), row["memory_id"]),
        )
        connection.commit()

    _sync_sqlite_to_json()
    return True


def delete_memory(memory_id: str, output_path: Path = OUTPUT_PATH) -> bool:
    """Delete a memory and its related task and embedding state."""
    with _get_connection() as connection:
        cursor = connection.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        deleted = cursor.rowcount > 0
        connection.commit()

    if not deleted:
        return False

    _delete_embedding_entry(memory_id)
    _sync_sqlite_to_json(output_path=output_path)
    return True


def export_memories_json() -> str:
    """Return the current memory store as formatted JSON."""
    return json.dumps([memory.model_dump() for memory in load_memory_records()], indent=2)


def get_memory_filter_options() -> dict[str, list[str]]:
    """Collect simple filter options from the current memory store."""
    memories = search_memories()
    return {
        "tags": sorted({tag for memory in memories for tag in memory.tags}),
        "priorities": ["Low", "Medium", "High", "Critical"],
    }


def build_context_block(memories: list[dict[str, object]] | list[MemoryRecord]) -> str:
    """Format retrieved memories into a compact prompt context block."""
    if not memories:
        return "No strongly relevant memory found."

    blocks: list[str] = []
    for index, item in enumerate(memories, start=1):
        memory = _coerce_to_memory_record(item)
        lines = [
            f"Memory {index}",
            f"Title: {memory.title}",
            f"Created At: {memory.created_at}",
            f"Summary: {memory.summary}",
        ]

        # Provide only high-signal context for the model, not raw storage artifacts.
        if memory.key_points:
            lines.append(f"Key Points: {'; '.join(memory.key_points)}")
        if memory.action_items:
            lines.append(f"Action Items: {'; '.join(memory.action_items)}")
        lines.append(f"Priority: {memory.priority}")
        if memory.tags:
            lines.append(f"Tags: {', '.join(memory.tags)}")

        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def format_previous_context(records: list[dict[str, object]]) -> str:
    """Backward-compatible wrapper around the context builder."""
    return build_context_block(records)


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


def _get_connection(sync_from_json: bool = True) -> sqlite3.Connection:
    """Open the SQLite store and optionally backfill it from JSON."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    _ensure_tables(connection)
    if sync_from_json:
        _sync_json_to_sqlite(connection)
    return connection


def _ensure_tables(connection: sqlite3.Connection) -> None:
    """Create lightweight storage tables when they do not exist yet."""
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            key_points TEXT NOT NULL,
            action_items TEXT NOT NULL,
            priority TEXT NOT NULL,
            tags TEXT NOT NULL,
            embedding TEXT,
            source_type TEXT NOT NULL,
            memory_type TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS tasks (
            id TEXT PRIMARY KEY,
            memory_id TEXT NOT NULL,
            task TEXT NOT NULL,
            owner TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
        );
        """
    )


def _sync_json_to_sqlite(connection: sqlite3.Connection) -> None:
    """Import older JSON-based memories into SQLite safely."""
    json_memories = _load_memory_records_from_json()
    if not json_memories:
        return

    embedding_lookup = _embedding_lookup_by_memory_id()
    for memory in json_memories:
        embedding = embedding_lookup.get(memory.id)
        _upsert_memory(connection, memory, embedding=embedding)
        if _count_tasks_for_memory(connection, memory.id) == 0:
            _save_tasks_for_memory(connection, memory)

    connection.commit()


def _sync_sqlite_to_json(
    memories: list[MemoryRecord] | None = None,
    output_path: Path = OUTPUT_PATH,
) -> None:
    """Mirror the current SQLite memory store back to JSON."""
    if memories is None:
        with _get_connection(sync_from_json=False) as connection:
            rows = connection.execute(
                """
                SELECT id, title, summary, key_points, action_items, priority, tags,
                       source_type, memory_type, created_at, updated_at
                FROM memories
                ORDER BY updated_at DESC
                """
            ).fetchall()
        memories = [_memory_from_row(row) for row in rows]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([memory.model_dump() for memory in memories], indent=2),
        encoding="utf-8",
    )


def _load_memory_records_from_json(output_path: Path = OUTPUT_PATH) -> list[MemoryRecord]:
    """Load legacy JSON memories directly when needed."""
    if not output_path.exists() or not output_path.read_text(encoding="utf-8").strip():
        return []

    try:
        data = json.loads(output_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []

    if isinstance(data, dict):
        raw_items = [data]
    elif isinstance(data, list):
        raw_items = data
    else:
        return []

    memories: list[MemoryRecord] = []
    for item in raw_items:
        if isinstance(item, dict):
            memories.append(_normalize_memory_record(item))

    return memories


def _upsert_memory(
    connection: sqlite3.Connection,
    memory: MemoryRecord,
    embedding: list[float] | None = None,
) -> None:
    """Insert or update a memory row without breaking existing data."""
    embedding_value = json.dumps(embedding) if embedding is not None else _current_embedding_json(connection, memory.id)
    connection.execute(
        """
        INSERT INTO memories (
            id, title, summary, key_points, action_items, priority, tags, embedding,
            source_type, memory_type, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            summary = excluded.summary,
            key_points = excluded.key_points,
            action_items = excluded.action_items,
            priority = excluded.priority,
            tags = excluded.tags,
            embedding = COALESCE(excluded.embedding, memories.embedding),
            source_type = excluded.source_type,
            memory_type = excluded.memory_type,
            created_at = excluded.created_at,
            updated_at = excluded.updated_at
        """,
        (
            memory.id,
            memory.title,
            memory.summary,
            json.dumps(memory.key_points),
            json.dumps(memory.action_items),
            memory.priority,
            json.dumps(memory.tags),
            embedding_value,
            memory.source_type,
            memory.memory_type,
            memory.created_at,
            memory.updated_at,
        ),
    )


def _save_tasks_for_memory(connection: sqlite3.Connection, memory: MemoryRecord) -> None:
    """Persist simple structured task rows derived from action items."""
    existing_statuses = {
        row["task"]: row["status"]
        for row in connection.execute(
            "SELECT task, status FROM tasks WHERE memory_id = ?",
            (memory.id,),
        ).fetchall()
    }

    connection.execute("DELETE FROM tasks WHERE memory_id = ?", (memory.id,))
    for task in _build_action_tasks(memory):
        status = existing_statuses.get(task.task, task.status)
        connection.execute(
            """
            INSERT INTO tasks (id, memory_id, task, owner, status)
            VALUES (?, ?, ?, ?, ?)
            """,
            (task.id, task.memory_id, task.task, task.owner, status),
        )


def _build_action_tasks(memory: MemoryRecord) -> list[ActionTask]:
    """Convert free-form action items into lightweight tracked tasks."""
    tasks: list[ActionTask] = []
    for action_item in memory.action_items:
        task_text, owner = _extract_task_and_owner(action_item)
        tasks.append(
            ActionTask(
                memory_id=memory.id,
                task=task_text,
                owner=owner,
                status="open",
            )
        )
    return tasks


def _extract_task_and_owner(action_item: str) -> tuple[str, str]:
    """Infer a simple owner from common action-item phrasings."""
    cleaned_item = clean_input_text(action_item)
    if not cleaned_item:
        return "Untitled task", "unknown"

    owner_first = re.match(
        r"^(?P<owner>[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)\s+(?:will|to|should|needs to|can)\s+(?P<task>.+)$",
        cleaned_item,
    )
    if owner_first:
        return owner_first.group("task").strip(" ."), owner_first.group("owner").strip()

    trailing_owner = re.match(
        r"^(?P<task>.+?)\s+[—-]\s+(?P<owner>[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)$",
        cleaned_item,
    )
    if trailing_owner:
        return trailing_owner.group("task").strip(" ."), trailing_owner.group("owner").strip()

    owner_prefix = re.match(
        r"^(?P<owner>[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?):\s*(?P<task>.+)$",
        cleaned_item,
    )
    if owner_prefix:
        return owner_prefix.group("task").strip(" ."), owner_prefix.group("owner").strip()

    return cleaned_item.strip(" ."), "unknown"


def _count_tasks_for_memory(connection: sqlite3.Connection, memory_id: str) -> int:
    """Count stored tasks for a memory without loading full rows."""
    row = connection.execute(
        "SELECT COUNT(*) AS count FROM tasks WHERE memory_id = ?",
        (memory_id,),
    ).fetchone()
    return int(row["count"]) if row is not None else 0


def _load_embedding_store() -> list[dict[str, object]]:
    """Load stored embedding entries safely."""
    if not EMBEDDINGS_PATH.exists():
        return []

    try:
        data = json.loads(EMBEDDINGS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []

    return data if isinstance(data, list) else []


def _write_embedding_store(items: list[dict[str, object]]) -> None:
    """Persist the compatibility embedding store."""
    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_PATH.write_text(json.dumps(items), encoding="utf-8")


def _embedding_lookup_by_memory_id() -> dict[str, list[float]]:
    """Build a lookup of stored embeddings keyed by memory id."""
    lookup: dict[str, list[float]] = {}
    for item in _load_embedding_store():
        memory_id = item.get("memory_id")
        embedding = item.get("embedding")
        if isinstance(memory_id, str) and isinstance(embedding, list):
            lookup[memory_id] = embedding
    return lookup


def _delete_embedding_entry(memory_id: str) -> None:
    """Remove a stored embedding entry safely."""
    remaining_items = [item for item in _load_embedding_store() if item.get("memory_id") != memory_id]
    _write_embedding_store(remaining_items)


def _normalize_memory_record(item: dict[str, object]) -> MemoryRecord:
    """Normalize a stored record and auto-fill missing metadata."""
    data = dict(item)
    data.setdefault("source_type", "manual")
    data.setdefault("memory_type", _infer_memory_type_from_record(data))
    data.setdefault("created_at", _iso_now())
    data.setdefault("updated_at", data.get("created_at", _iso_now()))
    return MemoryRecord.model_validate(data)


def _coerce_to_memory_record(
    item: ExtractionResult | MemoryRecord | dict[str, object] | sqlite3.Row,
    source_type: str = "manual",
    memory_type: str | None = None,
) -> MemoryRecord:
    """Convert extracted data into a stored memory record."""
    if isinstance(item, MemoryRecord):
        return item

    if isinstance(item, sqlite3.Row):
        return _memory_from_row(item)

    if isinstance(item, ExtractionResult):
        data = item.model_dump()
    else:
        data = dict(item)

    data.setdefault("source_type", source_type)
    data.setdefault("memory_type", memory_type or _infer_memory_type_from_record(data))
    data.setdefault("created_at", _iso_now())
    data.setdefault("updated_at", data.get("created_at", _iso_now()))
    return MemoryRecord.model_validate(data)


def _normalize_filters(filters: RetrievalFilters | dict[str, object] | None) -> RetrievalFilters:
    """Normalize filter input into a consistent object."""
    if isinstance(filters, RetrievalFilters):
        return filters
    if isinstance(filters, dict):
        return RetrievalFilters.model_validate(filters)
    return RetrievalFilters()


def _matches_filters(memory: MemoryRecord, filters: RetrievalFilters) -> bool:
    """Apply simple optional memory filters."""
    if filters.priority and memory.priority != filters.priority:
        return False
    if filters.memory_type and memory.memory_type != filters.memory_type:
        return False
    if filters.source_type and memory.source_type != filters.source_type:
        return False
    if filters.tags and not set(filters.tags).intersection(memory.tags):
        return False
    return True


def _is_usable_memory(memory: MemoryRecord) -> bool:
    """Skip guidance and fallback records during retrieval and memory browsing."""
    excluded_tags = {"input-guidance", "unprocessed"}
    return not excluded_tags.intersection(memory.tags)


def _memory_from_row(row: sqlite3.Row) -> MemoryRecord:
    """Convert a SQLite row into a validated memory record."""
    return MemoryRecord.model_validate(
        {
            "id": row["id"],
            "title": row["title"],
            "summary": row["summary"],
            "key_points": _parse_json_list(row["key_points"]),
            "action_items": _parse_json_list(row["action_items"]),
            "priority": row["priority"],
            "tags": _parse_json_list(row["tags"]),
            "source_type": row["source_type"],
            "memory_type": row["memory_type"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
    )


def _current_embedding_json(connection: sqlite3.Connection, memory_id: str) -> str | None:
    """Fetch the currently stored embedding payload for a memory."""
    row = connection.execute(
        "SELECT embedding FROM memories WHERE id = ?",
        (memory_id,),
    ).fetchone()
    if row is None:
        return None
    return row["embedding"]


def _parse_json_list(value: object) -> list[str]:
    """Read list-like JSON storage safely."""
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return [value] if value.strip() else []
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    return []


def _parse_embedding_value(value: object) -> list[float] | None:
    """Parse an embedding payload from SQLite storage."""
    if isinstance(value, list):
        return [float(item) for item in value]
    if isinstance(value, str) and value.strip():
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return None
        if isinstance(parsed, list):
            return [float(item) for item in parsed]
    return None


def _cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    """Compute cosine similarity between two vectors safely."""
    if not vector_a or not vector_b or len(vector_a) != len(vector_b):
        return 0.0

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def _compute_keyword_score(query_tokens: set[str], memory: MemoryRecord) -> float:
    """Score token overlap between the query and high-signal memory fields."""
    if not query_tokens:
        return 0.0

    memory_tokens = _tokenize_for_search(
        " ".join(
            [
                memory.title,
                memory.summary,
                " ".join(memory.tags),
                " ".join(memory.key_points),
            ]
        )
    )
    if not memory_tokens:
        return 0.0

    overlap = query_tokens.intersection(memory_tokens)
    return len(overlap) / len(query_tokens)


def _compute_priority_score(priority: str) -> float:
    """Map textual priority into a lightweight retrieval score."""
    return PRIORITY_WEIGHTS.get(priority, 0.25)


def _compute_recency_score(timestamp: str) -> float:
    """Give fresher memories a higher recency boost."""
    try:
        memory_time = datetime.fromisoformat(timestamp)
    except ValueError:
        return 0.3

    if memory_time.tzinfo is None:
        memory_time = memory_time.replace(tzinfo=timezone.utc)

    now = datetime.now(timezone.utc)
    age_in_days = max((now - memory_time).total_seconds() / 86400, 0)
    return 1 / (1 + age_in_days / 7)


def _tokenize_for_search(text: str) -> set[str]:
    """Tokenize text into simple searchable words."""
    lowered_text = clean_input_text(text).lower()
    tokens = re.findall(r"[a-z0-9]+", lowered_text)
    return {token for token in tokens if len(token) > 2 and token not in STOPWORDS}


def _build_record_text(memory: MemoryRecord) -> str:
    """Build a text representation of a memory for embeddings."""
    parts = [
        memory.title,
        memory.summary,
        " ".join(memory.key_points),
        " ".join(memory.action_items),
        memory.priority,
        " ".join(memory.tags),
    ]
    return clean_input_text("\n".join(part for part in parts if part))


def _build_search_text(memory: MemoryRecord) -> str:
    """Build a keyword-searchable text blob for a memory."""
    return " ".join(
        [
            memory.title,
            memory.summary,
            " ".join(memory.key_points),
            " ".join(memory.action_items),
            " ".join(memory.tags),
            memory.priority,
            memory.memory_type,
            memory.source_type,
        ]
    )


def _infer_memory_type_from_record(data: dict[str, object]) -> str:
    """Infer a simple memory type from the available text fields."""
    combined_text = " ".join(
        [
            str(data.get("title", "")),
            str(data.get("summary", "")),
            " ".join(str(item) for item in data.get("tags", []) if isinstance(item, str)),
        ]
    ).lower()

    if any(keyword in combined_text for keyword in ("meeting", "standup", "sync", "discussion")):
        return "meeting"
    if any(keyword in combined_text for keyword in ("task", "follow-up", "follow up", "owner")):
        return "task"
    if any(keyword in combined_text for keyword in ("decision", "approved", "decided")):
        return "decision"
    if any(keyword in combined_text for keyword in ("idea", "brainstorm", "concept")):
        return "idea"
    if any(keyword in combined_text for keyword in ("note", "notes")):
        return "note"
    return "general"


def _iso_now() -> str:
    """Return the current UTC time in ISO format."""
    return datetime.now(timezone.utc).isoformat()

"""Streamlit UI for the AI Memory Extractor project."""

from __future__ import annotations

import json

import streamlit as st

from src.extractor import extract_structured_insights
from src.schemas import RetrievalFilters
from src.utils import (
    delete_memory,
    export_memories_json,
    get_memory_filter_options,
    list_action_tasks,
    retrieve_relevant_records,
    search_memories,
    update_memory,
    update_task_status,
)


USE_CASE_OPTIONS = {
    "Standup blockers and owners": {
        "helper": "Best for daily updates with blockers, owners, and next steps.",
        "memory_type": "meeting",
    },
    "Project update with tasks": {
        "helper": "Use milestone updates, risks, assignments, and delivery follow-ups.",
        "memory_type": "task",
    },
    "Client/team discussion": {
        "helper": "Capture discussion summaries, client asks, decisions, and action items.",
        "memory_type": "decision",
    },
    "General notes": {
        "helper": "Use work-related notes that still contain useful status or action context.",
        "memory_type": "note",
    },
    "Short/unrelated text": {
        "helper": "This is useful for testing the guard, but it usually will not extract meaningful memory.",
        "memory_type": "general",
    },
}


def load_uploaded_text(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile | None) -> str:
    """Read uploaded text content safely."""
    if uploaded_file is None:
        return ""

    try:
        return uploaded_file.getvalue().decode("utf-8")
    except UnicodeDecodeError:
        return uploaded_file.getvalue().decode("utf-8", errors="ignore")


def load_uploaded_file_into_input() -> None:
    """Move uploaded text into the main input area."""
    uploaded_file = st.session_state.get("uploaded_file")
    uploaded_text = load_uploaded_text(uploaded_file)

    if uploaded_text:
        st.session_state.input_text = uploaded_text
        st.session_state.show_input_guard = False
        st.session_state.show_error = False


def clear_messages() -> None:
    """Hide submission warnings when the user edits the input."""
    st.session_state.show_input_guard = False
    st.session_state.show_error = False


def get_priority_class(priority: str) -> str:
    """Map priority values to CSS modifier classes."""
    return {
        "Low": "priority-low",
        "Medium": "priority-medium",
        "High": "priority-high",
        "Critical": "priority-critical",
    }.get(priority, "priority-low")


def render_styles() -> None:
    """Inject clean dark styling for the app."""
    st.markdown(
        """
        <style>
            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(59, 130, 246, 0.08), transparent 24%),
                    linear-gradient(180deg, #0b1020 0%, #0f172a 100%);
                color: #e5eefb;
            }

            .block-container {
                max-width: 980px;
                padding-top: 1.7rem;
                padding-bottom: 2rem;
            }

            .hero-card,
            .panel-card,
            .result-card,
            .memory-card {
                background: rgba(15, 23, 42, 0.84);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 22px;
                box-shadow: 0 20px 70px rgba(2, 8, 23, 0.28);
                backdrop-filter: blur(12px);
            }

            .hero-card {
                padding: 1.6rem 1.55rem;
                margin-bottom: 1.15rem;
            }

            .hero-title {
                color: #f8fbff;
                font-size: 2.25rem;
                font-weight: 800;
                letter-spacing: -0.04em;
                margin: 0;
            }

            .hero-subtitle {
                color: #94a3b8;
                font-size: 1rem;
                line-height: 1.6;
                margin: 0.55rem 0 0 0;
            }

            .panel-card {
                padding: 1.2rem 1.2rem 0.9rem 1.2rem;
                margin-bottom: 1rem;
            }

            .section-title {
                color: #f8fbff;
                font-size: 1.06rem;
                font-weight: 700;
                margin: 0 0 0.3rem 0;
            }

            .section-copy {
                color: #94a3b8;
                font-size: 0.92rem;
                line-height: 1.6;
                margin: 0 0 0.95rem 0;
            }

            .helper-text {
                color: #cbd5e1;
                font-size: 0.9rem;
                line-height: 1.55;
                margin: 0.3rem 0 0 0;
            }

            .result-card,
            .memory-card {
                padding: 1.1rem 1.15rem;
                margin-bottom: 0.85rem;
            }

            .result-title {
                font-size: 1.5rem;
                font-weight: 800;
                line-height: 1.3;
                color: #f8fbff;
                margin: 0;
            }

            .result-summary,
            .memory-summary {
                color: #cbd5e1;
                line-height: 1.7;
                margin: 0;
            }

            .label {
                color: #7dd3fc;
                font-size: 0.78rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.12em;
                margin-bottom: 0.6rem;
            }

            .subheading {
                color: #f8fbff;
                font-size: 1rem;
                font-weight: 700;
                margin-bottom: 0.65rem;
            }

            .bullet-list {
                margin: 0;
                padding-left: 1.15rem;
                color: #dbe7f5;
                line-height: 1.7;
            }

            .bullet-list li {
                margin-bottom: 0.35rem;
            }

            .badge-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.55rem;
                align-items: center;
            }

            .priority-badge,
            .tag {
                display: inline-flex;
                align-items: center;
                border-radius: 999px;
                padding: 0.42rem 0.78rem;
                font-size: 0.82rem;
                font-weight: 700;
                border: 1px solid rgba(148, 163, 184, 0.16);
            }

            .priority-low {
                background: rgba(148, 163, 184, 0.14);
                color: #cbd5e1;
            }

            .priority-medium {
                background: rgba(59, 130, 246, 0.16);
                color: #bfdbfe;
            }

            .priority-high {
                background: rgba(249, 115, 22, 0.16);
                color: #fdba74;
            }

            .priority-critical {
                background: rgba(239, 68, 68, 0.16);
                color: #fca5a5;
            }

            .tag {
                background: rgba(30, 41, 59, 0.92);
                color: #dbe7f5;
                font-weight: 600;
            }

            .score-text {
                color: #f8fbff;
                font-size: 0.9rem;
                font-weight: 700;
            }

            .task-line {
                color: #dbe7f5;
                font-size: 0.9rem;
                margin: 0;
            }

            div[data-testid="stTextArea"] textarea,
            div[data-testid="stFileUploaderDropzone"] {
                background: rgba(15, 23, 42, 0.64);
                color: #e5eefb;
                border-radius: 18px;
                border-color: rgba(148, 163, 184, 0.18);
            }

            div[data-testid="stTextArea"] textarea {
                min-height: 260px;
                border: 1px solid rgba(148, 163, 184, 0.16);
                padding: 1rem;
            }

            div[data-testid="stFileUploaderDropzone"] {
                min-height: 7rem;
                border: 1px dashed rgba(125, 211, 252, 0.28);
                background: rgba(15, 23, 42, 0.58);
            }

            .stButton > button,
            .stDownloadButton > button {
                width: 100%;
                border-radius: 14px;
                min-height: 2.8rem;
                border: 1px solid rgba(148, 163, 184, 0.18);
                background: linear-gradient(135deg, #111827 0%, #1e293b 100%);
                color: #f8fbff;
                font-weight: 700;
            }

            .stButton > button[kind="primary"] {
                background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%);
                border: none;
            }

            div[data-testid="stSidebar"] {
                background: rgba(10, 15, 28, 0.96);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the top-level app header."""
    st.markdown(
        """
        <div class="hero-card">
            <h1 class="hero-title">AI Memory Extractor</h1>
            <p class="hero-subtitle">
                Turn team updates, meeting notes, and project discussions into structured memory.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input_panel() -> tuple[str, str]:
    """Render the main input workflow."""
    selected_use_case = st.selectbox(
        "Use case",
        options=list(USE_CASE_OPTIONS.keys()),
        key="use_case",
    )
    helper_text = USE_CASE_OPTIONS[selected_use_case]["helper"]
    st.caption(helper_text)

    st.text_area(
        "Input text",
        key="input_text",
        placeholder="Paste meeting notes, team updates, project discussions, or client call summaries here...",
        on_change=clear_messages,
    )

    return selected_use_case, helper_text


def render_result_cards(result: dict[str, object]) -> None:
    """Render extracted insights as structured cards."""
    priority = str(result.get("priority", "Low"))
    tags = [str(tag) for tag in result.get("tags", [])]
    key_points = [str(item) for item in result.get("key_points", [])]
    action_items = [str(item) for item in result.get("action_items", [])]

    st.markdown(
        f"""
        <div class="result-card">
            <div class="label">Title</div>
            <h2 class="result-title">{result.get("title", "Untitled")}</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="result-card">
            <div class="label">Summary</div>
            <p class="result-summary">{result.get("summary", "")}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="result-card">
            <div class="subheading">Priority</div>
            <div class="badge-row">
                <span class="priority-badge {get_priority_class(priority)}">{priority}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    key_points_html = "".join(f"<li>{item}</li>" for item in key_points)
    st.markdown(
        f"""
        <div class="result-card">
            <div class="subheading">Key Points</div>
            {"<ul class='bullet-list'>" + key_points_html + "</ul>" if key_points else "<p class='result-summary'>No key points were extracted.</p>"}
        </div>
        """,
        unsafe_allow_html=True,
    )

    action_items_html = "".join(f"<li>{item}</li>" for item in action_items)
    st.markdown(
        f"""
        <div class="result-card">
            <div class="subheading">Action Items</div>
            {"<ul class='bullet-list'>" + action_items_html + "</ul>" if action_items else "<p class='result-summary'>No clear action items were identified.</p>"}
        </div>
        """,
        unsafe_allow_html=True,
    )

    tags_html = "".join(f"<span class='tag'>{tag}</span>" for tag in tags)
    st.markdown(
        f"""
        <div class="result-card">
            <div class="subheading">Tags</div>
            <div class="badge-row">
                {tags_html if tags else "<p class='result-summary'>No tags available.</p>"}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_retrieval_cards(matches: list[dict[str, object]]) -> None:
    """Render only the strongest retrieved memories."""
    if not matches:
        st.info("No strongly relevant memory found.")
        return

    st.markdown("#### Retrieved Memory")
    for item in matches[:5]:
        record = item.get("record", {})
        priority = str(record.get("priority", "Low"))
        tags = [str(tag) for tag in record.get("tags", [])][:3]
        tags_html = "".join(f"<span class='tag'>{tag}</span>" for tag in tags)
        st.markdown(
            f"""
            <div class="memory-card">
                <div class="subheading">{record.get("title", "Untitled")}</div>
                <p class="memory-summary">{record.get("summary", "")}</p>
                <div class="badge-row" style="margin-top: 0.8rem;">
                    <span class="priority-badge {get_priority_class(priority)}">{priority}</span>
                    {tags_html}
                    <span class="score-text">Score: {float(item.get("final_score", 0.0)):.2f}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_saved_memory_card(memory, show_delete: bool = True, key_prefix: str = "memory") -> None:
    """Render a compact memory card in the sidebar."""
    tags_html = "".join(f"<span class='tag'>{tag}</span>" for tag in memory.tags[:3])
    st.markdown(
        f"""
        <div class="memory-card">
            <div class="subheading">{memory.title}</div>
            <p class="memory-summary">{memory.summary}</p>
            <div class="badge-row" style="margin-top: 0.75rem;">
                <span class="priority-badge {get_priority_class(memory.priority)}">{memory.priority}</span>
                {tags_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Action Items**")
    if not memory.action_items:
        st.write("No action items")
    else:
        for item in memory.action_items:
            task = ""
            owner = "Unassigned"
            status = "pending"

            if isinstance(item, dict):
                task = str(item.get("task", "")).strip()
                owner = str(item.get("owner", "Unassigned")).strip() or "Unassigned"
                status = str(item.get("status", "pending")).strip() or "pending"
            else:
                task = str(item).strip()

            task = task or "Untitled task"
            st.markdown(f"• Task: {task}")
            st.markdown(f"&nbsp;&nbsp;Owner: {owner}")
            st.markdown(f"&nbsp;&nbsp;Status: {status}")
            st.write("")

    tags_value = st.text_input(
        "Tags",
        value=", ".join(memory.tags),
        key=f"{key_prefix}_memory_tags_{memory.id}",
    )
    priority_value = st.selectbox(
        "Priority",
        options=["Low", "Medium", "High", "Critical"],
        index=["Low", "Medium", "High", "Critical"].index(memory.priority),
        key=f"{key_prefix}_memory_priority_{memory.id}",
    )
    action_col, delete_col = st.columns(2)
    with action_col:
        if st.button("Save", key=f"{key_prefix}_memory_save_{memory.id}", use_container_width=True):
            updated_tags = [tag.strip() for tag in tags_value.split(",") if tag.strip()]
            update_memory(memory.id, tags=updated_tags, priority=priority_value)
            st.success("Memory updated.")
            st.rerun()
    with delete_col:
        if show_delete and st.button("Delete", key=f"{key_prefix}_memory_delete_{memory.id}", use_container_width=True):
            deleted = delete_memory(memory.id)
            if deleted:
                st.success("Memory deleted.")
                st.rerun()
            else:
                st.error("Could not delete memory. It may no longer exist in SQLite.")


def render_sidebar() -> None:
    """Render the sidebar workspace for storage, filters, and debug."""
    filter_options = get_memory_filter_options()

    with st.sidebar:
        st.markdown("### Workspace")
        st.file_uploader(
            "Upload .txt",
            type=["txt"],
            key="uploaded_file",
            on_change=load_uploaded_file_into_input,
            help="Optional text file import.",
        )

        saved_tab, task_tab, search_tab, debug_tab = st.tabs(["Saved Memories", "Task Tracker", "Search / Filters", "Debug"])

        with saved_tab:
            memories = search_memories()
            st.download_button(
                "Export JSON",
                data=export_memories_json(),
                file_name="memory_records.json",
                mime="application/json",
                use_container_width=True,
                key="sidebar_export_json",
            )
            if not memories:
                st.info("No saved memories yet.")
            else:
                for memory in memories[:10]:
                    with st.expander(memory.title, expanded=False):
                        render_saved_memory_card(memory, key_prefix="sidebar_saved")

        with task_tab:
            tasks = list_action_tasks(status="All")
            if not tasks:
                st.info("No tasks available.")
            for index, task in enumerate(tasks):
                checked = st.checkbox(
                    f"{task['task']} — {task['owner']}",
                    value=task["status"] == "completed",
                    key=f"task_tracker_checkbox_{task['memory_id']}_{task['id']}_{index}",
                )
                new_status = "completed" if checked else "open"
                if new_status != task["status"]:
                    update_task_status(task["id"], new_status)
                    st.rerun()
                st.caption(f"{task['memory_title']} • {task['priority']}")

        with search_tab:
            keyword = st.text_input(
                "Keyword",
                key="sidebar_search_keyword",
                placeholder="Search memories or tasks...",
            )
            selected_tags = st.multiselect(
                "Tags",
                options=filter_options["tags"],
                key="sidebar_filter_tags",
            )
            selected_priority = st.selectbox(
                "Priority",
                options=["All", *filter_options["priorities"]],
                key="sidebar_filter_priority",
            )
            task_status = st.selectbox(
                "Task Status",
                options=["All", "Open", "Completed"],
                key="sidebar_task_status",
            )

            filters = RetrievalFilters(
                tags=selected_tags,
                priority=None if selected_priority == "All" else selected_priority,
            )

            has_active_filter = bool(
                keyword.strip()
                or selected_tags
                or selected_priority != "All"
                or task_status != "All"
            )
            task_filtered_memory_ids = {
                task["memory_id"] for task in list_action_tasks(status=task_status)
            } if task_status != "All" else None

            st.markdown("#### Matching Memories")
            if not has_active_filter:
                st.info("Use search or filters to find saved memories.")
            elif keyword:
                memory_matches = retrieve_relevant_records(
                    keyword,
                    k=5,
                    filters=filters,
                    include_scores=True,
                )
                if not memory_matches:
                    st.info("No strongly relevant memory found.")
                for item in memory_matches:
                    record = item["record"]
                    if task_filtered_memory_ids is not None and record.get("id") not in task_filtered_memory_ids:
                        continue
                    tags_html = "".join(f"<span class='tag'>{tag}</span>" for tag in record.get("tags", [])[:3])
                    st.markdown(
                        f"""
                        <div class="memory-card">
                            <div class="subheading">{record.get("title", "Untitled")}</div>
                            <p class="memory-summary">{record.get("summary", "")}</p>
                            <div class="badge-row" style="margin-top: 0.75rem;">
                                <span class="priority-badge {get_priority_class(str(record.get("priority", "Low")))}">{record.get("priority", "Low")}</span>
                                {tags_html}
                                <span class="score-text">Score: {float(item.get("final_score", 0.0)):.2f}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                memory_results = search_memories(filters=filters)
                if task_filtered_memory_ids is not None:
                    memory_results = [memory for memory in memory_results if memory.id in task_filtered_memory_ids]
                for memory in memory_results[:8]:
                    render_saved_memory_card(memory, show_delete=False, key_prefix="memory_search")

        with debug_tab:
            st.markdown("#### Retrieval Scores")
            if st.session_state.retrieval_preview:
                for index, item in enumerate(st.session_state.retrieval_preview, start=1):
                    with st.expander(f"Match {index}", expanded=False):
                        st.json(
                            {
                                "title": item["record"].get("title", "Untitled"),
                                "final_score": round(float(item.get("final_score", 0.0)), 4),
                                "semantic_similarity": round(float(item.get("semantic_similarity", 0.0)), 4),
                                "keyword_score": round(float(item.get("keyword_score", 0.0)), 4),
                                "priority_score": round(float(item.get("priority_score", 0.0)), 4),
                                "recency_score": round(float(item.get("recency_score", 0.0)), 4),
                            },
                            expanded=False,
                        )
            else:
                st.info("No retrieval debug data yet.")

            st.markdown("#### Latest Result")
            if st.session_state.result:
                st.json(st.session_state.result, expanded=False)
            else:
                st.info("No extraction result yet.")


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(
        page_title="AI Memory Extractor",
        page_icon=":material/auto_awesome:",
        layout="wide",
    )
    render_styles()

    if "input_text" not in st.session_state:
        st.session_state.input_text = ""
    if "result" not in st.session_state:
        st.session_state.result = None
    if "retrieval_preview" not in st.session_state:
        st.session_state.retrieval_preview = []
    if "show_error" not in st.session_state:
        st.session_state.show_error = False
    if "show_input_guard" not in st.session_state:
        st.session_state.show_input_guard = False

    render_sidebar()
    render_header()

    st.markdown("### Input")
    selected_use_case, _ = render_input_panel()

    if st.session_state.show_input_guard:
        st.error(
            "Please provide meeting notes, team updates, project discussions, or similar work text with meaningful context."
        )
    elif st.session_state.show_error:
        st.error("Add some text or upload a .txt file before processing.")

    if st.button("Process", key="process_button", type="primary", use_container_width=True):
        cleaned_input = st.session_state.input_text.strip()

        if not cleaned_input:
            st.session_state.show_error = True
            st.session_state.show_input_guard = False
            st.session_state.result = None
            st.session_state.retrieval_preview = []
        else:
            st.session_state.show_error = False
            source_type = "txt_file" if st.session_state.get("uploaded_file") else "manual"
            memory_type = str(USE_CASE_OPTIONS[selected_use_case]["memory_type"])
            st.session_state.retrieval_preview = retrieve_relevant_records(
                cleaned_input,
                k=5,
                include_scores=True,
            )
            with st.spinner("Processing input..."):
                result = extract_structured_insights(
                    cleaned_input,
                    source_type=source_type,
                    memory_type=memory_type,
                )
            st.session_state.result = result.model_dump()
            st.session_state.show_input_guard = st.session_state.result.get("tags") == ["input-guidance"]
            if st.session_state.show_input_guard:
                st.session_state.retrieval_preview = []

    if st.session_state.result is not None and not st.session_state.show_input_guard:
        st.markdown("### Results")
        with st.expander("Retrieved Context Used", expanded=False):
            if not st.session_state.retrieval_preview:
                st.write("No relevant past context used.")
            else:
                for item in st.session_state.retrieval_preview:
                    record = item.get("record", {})
                    title = str(record.get("title", "Untitled"))
                    summary = str(record.get("summary", ""))
                    short_summary = summary if len(summary) <= 140 else f"{summary[:137].rstrip()}..."
                    score = float(item.get("final_score", 0.0))
                    st.markdown(f"- Memory: {title}")
                    st.markdown(f"  Score: {score:.2f}")
                    st.markdown(f"  Summary: {short_summary or 'No summary available.'}")
        render_retrieval_cards(st.session_state.retrieval_preview)
        render_result_cards(st.session_state.result)


if __name__ == "__main__":
    main()

"""Streamlit UI for the AI Memory Extractor project."""

from __future__ import annotations

import json

import streamlit as st

from src import sample_data as sample_data_module
from src.extractor import extract_structured_insights


DEFAULT_SAMPLE_TEXT = """
Team sync notes from Monday:

The customer onboarding rollout is behind schedule because the final approval from legal has not come through yet.
Sales wants the updated onboarding deck by Thursday for a high-stakes client demo.
Support has also reported a growing number of tickets related to account setup confusion.

We should finalize the revised onboarding flow, get legal review completed, and prepare a cleaner handoff guide for the support team.
Priya will follow up with legal this afternoon, and Jordan will update the deck before end of day Wednesday.
This is important because delays could impact the upcoming enterprise pilot and create additional churn risk.
""".strip()


def get_sample_text() -> str:
    """Return sample text from the sample module when available."""
    return getattr(sample_data_module, "SAMPLE_TEXT", DEFAULT_SAMPLE_TEXT)


def load_sample_into_input() -> None:
    """Populate the input box with the demo sample."""
    st.session_state.input_text = get_sample_text()
    st.session_state.show_input_guard = False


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


def clear_input_guard_message() -> None:
    """Hide the input guard warning when the user edits the input."""
    st.session_state.show_input_guard = False


def get_priority_class(priority: str) -> str:
    """Map priority values to CSS modifier classes."""
    return {
        "Low": "priority-low",
        "Medium": "priority-medium",
        "High": "priority-high",
        "Critical": "priority-critical",
    }.get(priority, "priority-low")


def render_styles() -> None:
    """Inject custom styling for a premium dark interface."""
    st.markdown(
        """
        <style>
            .stApp {
                background:
                    radial-gradient(circle at top left, rgba(59, 130, 246, 0.10), transparent 26%),
                    radial-gradient(circle at top right, rgba(249, 115, 22, 0.08), transparent 20%),
                    linear-gradient(180deg, #0b1020 0%, #0f172a 100%);
                color: #e5eefb;
            }

            .block-container {
                max-width: 1240px;
                padding-top: 1.8rem;
                padding-bottom: 2rem;
            }

            .hero-card,
            .result-card,
            .empty-card,
            .section-intro {
                background: rgba(15, 23, 42, 0.82);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 24px;
                box-shadow: 0 24px 80px rgba(2, 8, 23, 0.34);
                backdrop-filter: blur(14px);
            }

            .hero-card {
                padding: 1.65rem 1.7rem;
                margin-bottom: 1.4rem;
            }

            .eyebrow {
                color: #7dd3fc;
                font-size: 0.82rem;
                font-weight: 700;
                letter-spacing: 0.14em;
                text-transform: uppercase;
                margin-bottom: 0.6rem;
            }

            .hero-title {
                font-size: 2.4rem;
                font-weight: 800;
                color: #f8fbff;
                letter-spacing: -0.04em;
                margin: 0;
            }

            .hero-subtitle {
                margin-top: 0.65rem;
                color: #94a3b8;
                font-size: 1.02rem;
                line-height: 1.7;
            }

            .section-label {
                font-size: 0.86rem;
                font-weight: 700;
                color: #7dd3fc;
                text-transform: uppercase;
                letter-spacing: 0.12em;
                margin-bottom: 0.75rem;
            }

            .section-intro,
            .empty-card {
                padding: 1.15rem 1.25rem;
                margin-bottom: 0.95rem;
            }

            .empty-card {
                min-height: 520px;
                display: flex;
                align-items: center;
                justify-content: center;
                text-align: center;
                color: #94a3b8;
                line-height: 1.7;
            }

            .result-card {
                padding: 1.25rem 1.3rem;
                margin-bottom: 0.95rem;
            }

            .section-intro-title {
                color: #f8fbff;
                font-size: 1.06rem;
                font-weight: 700;
                margin: 0;
            }

            .section-intro-copy {
                color: #94a3b8;
                font-size: 0.94rem;
                line-height: 1.65;
                margin: 0.45rem 0 0 0;
            }

            .guidance-card {
                background: rgba(15, 23, 42, 0.58);
                border: 1px solid rgba(148, 163, 184, 0.14);
                border-radius: 18px;
                padding: 0.95rem 1rem;
                margin-bottom: 0.85rem;
            }

            .guidance-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 0.75rem;
                margin-top: 0.75rem;
            }

            .guidance-block {
                background: rgba(2, 8, 23, 0.22);
                border: 1px solid rgba(148, 163, 184, 0.12);
                border-radius: 14px;
                padding: 0.8rem;
            }

            .guidance-title {
                font-size: 0.82rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                margin-bottom: 0.55rem;
            }

            .guidance-title.valid {
                color: #7dd3fc;
            }

            .guidance-title.invalid {
                color: #fda4af;
            }

            .guidance-list {
                margin: 0;
                padding-left: 1rem;
                color: #cbd5e1;
                line-height: 1.55;
            }

            .guard-message {
                background: rgba(120, 53, 15, 0.22);
                border: 1px solid rgba(251, 146, 60, 0.28);
                border-radius: 16px;
                padding: 0.85rem 0.95rem;
                margin-bottom: 0.85rem;
                color: #fed7aa;
            }

            .guard-message strong {
                color: #fff7ed;
            }

            .result-title {
                font-size: 1.7rem;
                font-weight: 800;
                line-height: 1.3;
                color: #f8fbff;
                margin: 0 0 0.65rem 0;
            }

            .result-summary {
                color: #cbd5e1;
                font-size: 1rem;
                line-height: 1.75;
                margin: 0;
            }

            .card-heading {
                color: #f8fbff;
                font-weight: 700;
                font-size: 1.02rem;
                margin-bottom: 0.7rem;
            }

            .bullet-list {
                margin: 0;
                padding-left: 1.2rem;
                color: #dbe7f5;
                line-height: 1.7;
            }

            .bullet-list li {
                margin-bottom: 0.45rem;
            }

            .muted-text {
                color: #94a3b8;
                margin: 0;
                line-height: 1.7;
            }

            .badge-row {
                display: flex;
                flex-wrap: wrap;
                gap: 0.7rem;
                align-items: center;
            }

            .priority-badge {
                display: inline-flex;
                align-items: center;
                border-radius: 999px;
                padding: 0.5rem 0.9rem;
                font-size: 0.9rem;
                font-weight: 700;
                border: 1px solid transparent;
            }

            .priority-low {
                background: rgba(148, 163, 184, 0.14);
                color: #cbd5e1;
                border-color: rgba(148, 163, 184, 0.28);
            }

            .priority-medium {
                background: rgba(59, 130, 246, 0.16);
                color: #bfdbfe;
                border-color: rgba(96, 165, 250, 0.34);
            }

            .priority-high {
                background: rgba(249, 115, 22, 0.16);
                color: #fdba74;
                border-color: rgba(251, 146, 60, 0.34);
            }

            .priority-critical {
                background: rgba(239, 68, 68, 0.16);
                color: #fca5a5;
                border-color: rgba(248, 113, 113, 0.34);
            }

            .tag {
                display: inline-flex;
                align-items: center;
                border-radius: 999px;
                padding: 0.45rem 0.78rem;
                font-size: 0.82rem;
                font-weight: 600;
                background: rgba(30, 41, 59, 0.9);
                color: #dbe7f5;
                border: 1px solid rgba(148, 163, 184, 0.16);
            }

            div[data-testid="stTextArea"] textarea,
            div[data-testid="stFileUploaderDropzone"] {
                background: rgba(15, 23, 42, 0.64);
                color: #e5eefb;
                border-radius: 18px;
                border-color: rgba(148, 163, 184, 0.18);
            }

            div[data-testid="stTextArea"] textarea {
                min-height: 360px;
                border: 1px solid rgba(148, 163, 184, 0.16);
                padding: 1rem;
            }

            div[data-testid="stFileUploader"] {
                margin-bottom: 1rem;
            }

            div[data-testid="stFileUploaderDropzone"] {
                min-height: 8.5rem;
                border: 1px dashed rgba(125, 211, 252, 0.34);
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 1rem;
                background:
                    linear-gradient(180deg, rgba(15, 23, 42, 0.78) 0%, rgba(15, 23, 42, 0.62) 100%);
            }

            div[data-testid="stFileUploaderDropzone"] small,
            div[data-testid="stFileUploaderDropzone"] span,
            div[data-testid="stFileUploaderDropzoneInstructions"] {
                color: #94a3b8 !important;
            }

            div[data-testid="stFileUploaderFile"] {
                background: rgba(30, 41, 59, 0.85);
                border: 1px solid rgba(148, 163, 184, 0.18);
                border-radius: 14px;
            }

            div[data-testid="stMarkdownContainer"] p {
                color: inherit;
            }

            .stButton > button,
            .stDownloadButton > button {
                width: 100%;
                border-radius: 14px;
                min-height: 2.9rem;
                border: 1px solid rgba(148, 163, 184, 0.18);
                background: linear-gradient(135deg, #111827 0%, #1e293b 100%);
                color: #f8fbff;
                font-weight: 700;
                box-shadow: 0 14px 34px rgba(2, 8, 23, 0.22);
            }

            .stButton > button[kind="primary"] {
                background: linear-gradient(135deg, #2563eb 0%, #0ea5e9 100%);
                border: none;
            }

            div[data-testid="column"] {
                display: flex;
                flex-direction: column;
            }

            div[data-testid="column"] > div {
                width: 100%;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the hero section at the top of the app."""
    st.markdown(
        """
        <div class="hero-card">
            <div class="eyebrow">GenAI Productivity Tool</div>
            <h1 class="hero-title">AI Memory Extractor</h1>
            <p class="hero-subtitle">
                Turn meeting notes, standups, project discussions, and team status updates into structured, actionable insights
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_intro(label: str, title: str, copy: str) -> None:
    """Render a compact section intro card to anchor each column."""
    st.markdown(
        f"""
        <div class="section-intro">
            <div class="section-label">{label}</div>
            <h3 class="section-intro-title">{title}</h3>
            <p class="section-intro-copy">{copy}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input_guidance() -> None:
    """Show compact guidance for the expected meeting-notes input format."""
    st.markdown(
        """
        <div class="guidance-card">
            <div class="section-label">Accepted Input</div>
            <p class="section-intro-copy" style="margin-top: 0;">
                Best results come from meeting notes, standups, project updates, and short team discussion summaries.
            </p>
            <div class="guidance-grid">
                <div class="guidance-block">
                    <div class="guidance-title valid">Valid Examples</div>
                    <ul class="guidance-list">
                        <li>Standup notes with blockers, owners, and deadlines</li>
                        <li>Project update with follow-ups and assigned tasks</li>
                        <li>Team discussion summary from a client meeting</li>
                    </ul>
                </div>
                <div class="guidance-block">
                    <div class="guidance-title invalid">Not Ideal</div>
                    <ul class="guidance-list">
                        <li>Personal reminders with no team context</li>
                        <li>General knowledge questions or unrelated chat</li>
                        <li>Very short text without tasks or updates</li>
                    </ul>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input_guard_message() -> None:
    """Show a clear UI message when the input fails the meeting-notes guard."""
    st.markdown(
        """
        <div class="guard-message">
            <strong>This input needs more team context.</strong><br>
            Provide meeting notes, standup updates, project updates, or team discussion text with tasks, status changes, blockers, owners, or follow-ups.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_output(result: dict[str, object]) -> None:
    """Render extracted insights using styled cards."""
    priority = str(result.get("priority", "Low"))
    tags = result.get("tags", [])
    key_points = result.get("key_points", [])
    action_items = result.get("action_items", [])

    st.markdown(
        f"""
        <div class="result-card">
            <div class="section-label">Extracted Title</div>
            <h2 class="result-title">{result.get("title", "Untitled")}</h2>
            <div class="section-label" style="margin-top: 1rem;">Summary</div>
            <p class="result-summary">{result.get("summary", "")}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="result-card">
            <div class="card-heading">Priority</div>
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
            <div class="card-heading">Key Points</div>
            {"<ul class='bullet-list'>" + key_points_html + "</ul>" if key_points else "<p class='muted-text'>No key points were extracted.</p>"}
        </div>
        """,
        unsafe_allow_html=True,
    )

    action_items_html = "".join(f"<li>{item}</li>" for item in action_items)
    st.markdown(
        f"""
        <div class="result-card">
            <div class="card-heading">Action Items</div>
            {"<ul class='bullet-list'>" + action_items_html + "</ul>" if action_items else "<p class='muted-text'>No clear action items were identified from the text.</p>"}
        </div>
        """,
        unsafe_allow_html=True,
    )

    tags_html = "".join(f"<span class='tag'>{tag}</span>" for tag in tags)
    st.markdown(
        f"""
        <div class="result-card">
            <div class="card-heading">Tags</div>
            <div class="badge-row">
                {tags_html if tags else "<p class='muted-text'>No tags available.</p>"}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(
        page_title="AI Memory Extractor",
        page_icon=":material/auto_awesome:",
        layout="wide",
    )
    render_styles()
    render_header()

    if "input_text" not in st.session_state:
        st.session_state.input_text = ""
    if "result" not in st.session_state:
        st.session_state.result = None
    if "show_error" not in st.session_state:
        st.session_state.show_error = False
    if "show_input_guard" not in st.session_state:
        st.session_state.show_input_guard = False

    left_column, right_column = st.columns([1.02, 0.98], gap="large")

    with left_column:
        render_section_intro(
            "Meeting Notes Input",
            "Add team updates and discussion notes",
            "Paste meeting notes, standup summaries, or project updates to extract follow-ups, blockers, and action items.",
        )
        render_input_guidance()

        st.file_uploader(
            "Upload text file",
            type=["txt"],
            key="uploaded_file",
            on_change=load_uploaded_file_into_input,
            help="Upload a .txt file or paste content manually.",
        )

        st.text_area(
            "Paste raw text",
            key="input_text",
            placeholder="Paste meeting notes, standup updates, project discussions, or task/status updates here...",
            label_visibility="visible",
            on_change=clear_input_guard_message,
        )

        if st.session_state.show_input_guard:
            render_input_guard_message()

        action_col, sample_col = st.columns(2)
        with sample_col:
            st.button(
                "Load Sample",
                use_container_width=True,
                on_click=load_sample_into_input,
            )

        with action_col:
            if st.button("Extract Insights", type="primary", use_container_width=True):
                cleaned_input = st.session_state.input_text.strip()

                if not cleaned_input:
                    st.session_state.show_error = True
                    st.session_state.show_input_guard = False
                    st.session_state.result = None
                else:
                    st.session_state.show_error = False
                    with st.spinner("Extracting structured insights..."):
                        result = extract_structured_insights(cleaned_input)
                    st.session_state.result = result.model_dump()
                    st.session_state.show_input_guard = (
                        st.session_state.result.get("tags") == ["input-guidance"]
                    )

        if st.session_state.show_error:
            st.warning("Add some input text or upload a .txt file before running extraction.")

    with right_column:
        if st.session_state.result is None:
            render_section_intro(
                "Structured Output",
                "Review meeting insights",
                "Your structured summary, key points, action items, priority, and tags will appear here for meeting notes and team updates.",
            )
            st.markdown(
                """
                <div class="empty-card">
                    <div>
                        <h3 style="margin: 0 0 0.8rem 0; color: #f8fbff;">Insights will appear here</h3>
                        <p style="margin: 0;">
                            Paste meeting notes, upload a team update, or load the sample to generate a polished structured summary.
                        </p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            render_section_intro(
                "Structured Output",
                "Review meeting insights",
                "Your extracted result is organized into concise cards for fast scanning and easy download.",
            )
            if st.session_state.result.get("tags") == ["input-guidance"]:
                st.markdown(
                    """
                    <div class="empty-card">
                        <div>
                            <h3 style="margin: 0 0 0.8rem 0; color: #f8fbff;">Waiting for meeting-focused input</h3>
                            <p style="margin: 0;">
                                Use the guidance on the left and submit meeting notes, standup updates, project discussions, or team status text.
                            </p>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                render_output(st.session_state.result)
                st.download_button(
                    "Download JSON",
                    data=json.dumps(st.session_state.result, indent=2),
                    file_name="extracted_result.json",
                    mime="application/json",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()

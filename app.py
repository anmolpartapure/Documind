"""Local Gradio interface. Run python app.py after installing requirements."""
import os
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr

from chat import NO_ANSWER, answer_question, build_retrieval_query, trim_history
from ingest import IngestionError, ingest_pdf
from retriever import RetrievalError, retrieve_chunks

LOCAL_MODE = "Local search (no API key)"
CLAUDE_MODE = "Claude answers (API key)"

EMPTY_SOURCES = (
    '<div class="empty-sources">Retrieved passages will appear here after '
    'your first question. Open a source to read the original text.</div>'
)
CSS = """
body, .gradio-container { background: #080d19 !important; color: #e8eefc; }
.gradio-container { max-width: 1380px !important; margin: auto; }
#brand { padding: 30px 4px 26px; }
.eyebrow { color: #929aff; font-size: 11px; font-weight: 700;
    letter-spacing: 0.19em; text-transform: uppercase; margin-bottom: 10px; }
.brand-title { font-size: clamp(32px, 5vw, 46px); font-weight: 750;
    letter-spacing: -0.045em; margin: 0; line-height: 1.1; }
.brand-subtitle { font-size: 17px; color: #b9c7df; margin: 10px 0 6px; }
.brand-description { color: #8798b5; font-size: 14px; line-height: 1.65; }
#sidebar { background: #101929; border: 1px solid #25324a;
    border-radius: 20px; padding: 22px; }
#workspace { padding-left: 12px; }
#conversation { border: 1px solid #25324a; border-radius: 18px; }
#status { padding: 12px; border: 1px solid #2b3951; border-radius: 12px;
    background: #0b1424; color: #a9bbd8; font-size: 13px; }
#status p { margin: 0; }
.section-heading { color: #e8eefc; font-size: 15px; font-weight: 650;
    margin: 6px 0 15px; }
.section-note { color: #8798b5; font-size: 12px; line-height: 1.6; }
.document-card { margin: 4px 0 12px; padding: 14px;
    border: 1px solid #283650; border-radius: 12px; background: #0b1424; }
.document-label { color: #8e9fbd; font-size: 10px; letter-spacing: .12em;
    text-transform: uppercase; margin-bottom: 8px; }
.document-name { font-size: 14px; color: #e2e9fa; overflow-wrap: anywhere; }
.document-stats { display: flex; gap: 28px; margin-top: 16px; }
.document-stat { font-size: 23px; color: #b3b7ff; }
.document-stat small { display: block; font-size: 11px; color: #8e9fbd; }
.empty-sources { border: 1px dashed #2a3951; border-radius: 14px;
    padding: 24px; color: #8798b5; font-size: 13px; line-height: 1.7; }
.source-card { border: 1px solid #283650; background: #101929;
    border-radius: 12px; margin: 9px 0; overflow: hidden; }
.source-card summary { padding: 15px 17px; cursor: pointer;
    font-size: 13px; color: #dce6f9; }
.source-score { float: right; color: #9ca5ff; font-size: 12px; }
.source-file { padding: 0 17px; font-size: 11px; color: #8c9fbd;
    overflow-wrap: anywhere; }
.source-text { padding: 12px 17px 17px; color: #c3d0e8;
    font-size: 13px; line-height: 1.8; white-space: pre-wrap;
    overflow-wrap: anywhere; }
#footer { text-align: center; color: #7083a2; font-size: 11px;
    padding: 28px 0 12px; }
button { border-radius: 10px !important; }
@media (max-width: 768px) {
    #workspace { padding-left: 0; }
    #sidebar { padding: 17px; }
    .source-score { float: none; display: block; margin-top: 6px; }
}
"""


def new_session(document: dict | None = None) -> dict[str, Any]:
    """Return fresh containers; never share mutable history between sessions."""
    return {
        "document": dict(document or {}), "history": [], "messages": [],
        "sources": EMPTY_SOURCES,
    }


def document_card(document: dict) -> str:
    """Escape filenames because uploaded filenames are untrusted input."""
    name = escape(str(document.get("document_filename", "No document processed")))
    pages = int(document.get("num_pages", 0))
    chunks = int(document.get("num_chunks", 0))
    return (
        '<div class="document-card"><div class="document-label">Active document</div>'
        f'<div class="document-name">{name}</div><div class="document-stats">'
        f'<div class="document-stat">{pages}<small>Pages</small></div>'
        f'<div class="document-stat">{chunks}<small>Passages</small></div></div></div>'
    )


def source_cards(sources: list[dict], open_first: bool = False) -> str:
    """Show evidence as escaped plain text, never PDF-provided executable HTML."""
    if not sources:
        return EMPTY_SOURCES
    cards = []
    for index, source in enumerate(sources[:4], start=1):
        page = int(source["page_number"])
        similarity = float(source["similarity"])
        distance = float(source["distance"])
        expanded = " open" if open_first and index == 1 else ""
        cards.append(
            f'<details class="source-card"{expanded}>'
            f'<summary>Source {index} · Page {page}'
            f'<span class="source-score">Cosine similarity {similarity:.3f}</span>'
            '</summary><div class="source-file">'
            f'{escape(str(source["document_filename"]))} · '
            f'Cosine distance {distance:.3f} (lower is closer)</div>'
            f'<div class="source-text">{escape(str(source["text"]))}</div></details>'
        )
    return "".join(cards)


def select_document(file_path: str | None):
    """Selecting any new file invalidates the previous document."""
    session = new_session()
    status = (
        "PDF selected. Click **Process Document** to prepare it."
        if file_path else "Upload a text-based PDF to begin."
    )
    return session, [], EMPTY_SOURCES, document_card({}), status, ""


def process_document(file_path: str | None, progress=gr.Progress()):
    """Build a fresh collection, clearing old history even if processing fails."""
    session = new_session()
    if not file_path:
        return session, [], EMPTY_SOURCES, document_card({}), "Select a PDF first.", ""
    try:
        progress(0.1, desc="Reading PDF and preparing local embeddings…")
        document = ingest_pdf(
            Path(file_path),
            progress=lambda value, description: progress(value, desc=description),
        )
        progress(1.0, desc="Document ready")
        session = new_session(document)
        status = "**Document ready.** Ask a question to explore its contents."
    except IngestionError as error:
        status = str(error)
    except Exception:
        # Raw exceptions can contain local paths or provider details.
        status = "The document could not be processed. Try another PDF or restart the app."
    return session, [], EMPTY_SOURCES, document_card(session["document"]), status, ""


def clear_conversation(session: dict | None):
    """Keep the collection reference and embeddings while clearing chat."""
    clean = new_session((session or {}).get("document"))
    status = "Conversation cleared. Your document is still ready."
    if not clean["document"]:
        status = "Conversation cleared. Upload and process a PDF to begin."
    return clean, [], EMPTY_SOURCES, status, ""


def is_claude_configured() -> bool:
    """Check readiness without sending a request or exposing credentials."""
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    model = os.getenv("CLAUDE_MODEL", "").strip()
    return bool(
        key and key != "your_anthropic_api_key_here"
        and model and model != "your_supported_claude_model_id_here"
    )


def local_search_message(sources: list[dict]) -> str:
    """Describe search results without presenting them as a generated answer."""
    if not sources:
        return NO_ANSWER
    pages = ", ".join(f"Page {page}" for page in sorted(
        {int(source["page_number"]) for source in sources}
    ))
    count = len(sources)
    noun = "passage" if count == 1 else "passages"
    return (
        f"Local search found the {count} closest {noun} ({pages}). "
        "The first source is expanded below; open the others to read more.\n\n"
        "These are search results, not a generated answer. "
        "Check the passages to see whether they answer your question."
    )


def respond(
    question: str, session: dict | None, mode: str = LOCAL_MODE
):
    """Retrieve evidence using only this browser session's collection."""
    current = session or new_session()
    question = (question or "").strip()
    if not question:
        return current, current["messages"], current["sources"], "Type a question first.", ""
    if not current.get("document"):
        return (
            current, current["messages"], current["sources"],
            "Upload and process a PDF before asking a question.", question,
        )

    messages = list(current["messages"])
    history = list(current["history"])
    sources = []
    error = True
    use_claude = mode == CLAUDE_MODE and is_claude_configured()
    try:
        query = build_retrieval_query(question, history)
        sources = retrieve_chunks(query, current["document"]["collection_name"])
        if use_claude:
            result = answer_question(question, sources, history)
            answer, error = result.answer, result.error
        else:
            # Searching is a complete local operation, not a configuration error.
            answer = local_search_message(sources)
            if mode == CLAUDE_MODE and sources:
                answer = (
                    "Claude answers aren't configured yet. "
                    "Showing local search results instead.\n\n" + answer
                )
            error = False
    except RetrievalError as retrieval_error:
        answer = str(retrieval_error)
    except Exception:
        answer = "Something went wrong while answering. Please try again."

    turn = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    messages.extend(turn)
    # Operational errors remain visible but do not become conversation context.
    if not error:
        history = trim_history(history + turn)
    updated = {
        "document": dict(current["document"]), "history": history,
        "messages": messages, "sources": source_cards(sources, open_first=not use_claude),
    }
    if error:
        status = "Please review the message above."
    elif use_claude:
        status = "Ready for your next question."
    else:
        status = "Local search complete. No API key needed."
    return updated, messages, updated["sources"], status, ""


def create_app() -> gr.Blocks:
    """Construct the UI without starting a server or downloading a model."""
    with gr.Blocks(
        title="DocuMind · Intelligent Document Assistant",
        analytics_enabled=False, delete_cache=(3600, 86400),
    ) as demo:
        state = gr.State(value=new_session())
        gr.HTML(
            '<div id="brand"><div class="eyebrow">Your documents, understood</div>'
            '<h1 class="brand-title">DocuMind<span style="color:#929aff">.</span></h1>'
            '<p class="brand-subtitle">Intelligent Document Assistant</p>'
            '<p class="brand-description">Ask naturally. Find answers grounded in your PDF, '
            'with page citations and the passages behind every response.</p></div>'
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=280, elem_id="sidebar"):
                gr.HTML('<div class="section-heading">01 &nbsp; Your document</div>')
                upload = gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath")
                process = gr.Button("Process Document", variant="primary")
                status = gr.Markdown("Upload a text-based PDF to begin.", elem_id="status")
                info = gr.HTML(document_card({}))
                clear = gr.Button("Clear Conversation", variant="secondary")
                gr.HTML(
                    '<p class="section-note">Text extraction and search run locally. '
                    'Generating an answer sends retrieved passages and recent chat '
                    'to Anthropic. Use documents you are authorized to share.</p>'
                )
            with gr.Column(scale=3, min_width=340, elem_id="workspace"):
                gr.HTML('<div class="section-heading">02 &nbsp; Ask your document</div>')
                mode = gr.Radio(
                    choices=[LOCAL_MODE, CLAUDE_MODE], value=LOCAL_MODE,
                    label="Response mode",
                )
                gr.Markdown(
                    "Local search shows PDF passages without an API key. "
                    "Choose Claude answers when you have configured the API."
                )
                chatbot = gr.Chatbot(
                    value=[], label="Conversation", height=430, elem_id="conversation",
                    placeholder=("Welcome to DocuMind<br>Process a PDF, then ask about its "
                                 "ideas, facts, or conclusions."),
                    sanitize_html=True,
                )
                with gr.Row():
                    question = gr.Textbox(
                        label="Your question", show_label=False, scale=6,
                        placeholder="What are the main findings in this document?",
                        lines=1, max_lines=4,
                    )
                    send = gr.Button("Send", variant="primary", scale=1, min_width=90)
                gr.HTML('<div class="section-heading">03 &nbsp; Retrieved sources</div>')
                sources = gr.HTML(EMPTY_SOURCES)
        gr.HTML('<div id="footer">Powered by Claude AI, Sentence Transformers and ChromaDB</div>')

        # One queue ensures an old answer finishes before a document reset,
        # preventing a running answer from restoring old state after that reset.
        # This simple CPU-oriented version serializes work across sessions too.
        event_options = {
            "concurrency_id": "document_operations", "concurrency_limit": 1,
            "api_visibility": "private",
        }
        reset_outputs = [state, chatbot, sources, info, status, question]
        upload.change(select_document, [upload], reset_outputs, **event_options)
        process.click(process_document, [upload], reset_outputs, **event_options)
        clear.click(
            clear_conversation, [state], [state, chatbot, sources, status, question],
            **event_options,
        )
        response_outputs = [state, chatbot, sources, status, question]
        send.click(respond, [question, state, mode], response_outputs, **event_options)
        question.submit(respond, [question, state, mode], response_outputs, **event_options)
    return demo


def main() -> None:
    theme = gr.themes.Base(primary_hue="indigo", neutral_hue="slate").set(
        body_background_fill="#080d19", body_background_fill_dark="#080d19",
        body_text_color="#e8eefc", body_text_color_dark="#e8eefc",
        block_background_fill="#111a2a", block_background_fill_dark="#111a2a",
        block_label_text_color="#b7c2db", block_label_text_color_dark="#b7c2db",
        input_background_fill="#0b1322", input_background_fill_dark="#0b1322",
    )
    create_app().queue(max_size=32).launch(
        server_name="127.0.0.1", share=False, theme=theme, css=CSS,
        footer_links=[], show_error=False,
    )


if __name__ == "__main__":
    main()

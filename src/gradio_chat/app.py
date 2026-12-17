from __future__ import annotations

import base64
import time
import uuid
from pathlib import Path
from typing import Any

import gradio as gr

from gradio_chat.agent import DEFAULT_MAX_OUTPUT_TOKENS, stream_response
from gradio_chat.config import logger
from gradio_chat.models import get_available_models

APP_TITLE = "Arivedha Chat"
MAX_OUTPUT_TOKENS = 8192
CHAT_INPUT_SOURCES = ["upload", "microphone"]
CHAT_FILE_TYPES = ["image", "audio", "video", ".pdf", ".txt"]
ASSETS_DIR = Path(__file__).parent / "assets"
STYLES_FILE = ASSETS_DIR / "styles.css"
ICON_FILE = ASSETS_DIR / "arivedha_dark-icon-512.png"
FAVICON_FILE = ASSETS_DIR / "favicon-32.png"
USER_ICON_FILE = ASSETS_DIR / "user-avatar.png"


def _file_data_uri(path: Path) -> str:
    """Return a base64 data URI for a PNG asset if it exists."""
    if not path.is_file():
        return ""
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


ICON_DATA_URI = _file_data_uri(ICON_FILE)
FAVICON_DATA_URI = _file_data_uri(FAVICON_FILE) or ICON_DATA_URI

INIT_CLIENT_JS = f"""
() => {{
    const saved = localStorage.getItem("gradio_chat_theme");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const isDark = saved ? saved === "dark" : prefersDark;
    document.body.classList.toggle("dark", isDark);

    const faviconHref = {FAVICON_DATA_URI!r};
    if (faviconHref) {{
        document.querySelectorAll("link[rel*='icon']").forEach((el) => el.remove());
        const link = document.createElement("link");
        link.rel = "icon";
        link.type = "image/png";
        link.href = faviconHref;
        document.head.appendChild(link);
    }}

    return isDark ? "Light mode" : "Dark mode";
}}
"""

THEME_TOGGLE_JS = """
() => {
    const isDark = document.body.classList.toggle("dark");
    localStorage.setItem("gradio_chat_theme", isDark ? "dark" : "light");
    return isDark ? "Light mode" : "Dark mode";
}
"""

FOCUS_COMPOSER_JS = """
() => {
    const el = document.querySelector("#composer textarea");
    if (el) el.focus();
}
"""


def build_theme() -> gr.themes.Soft:
    """Create the Gradio Soft theme using the Arivedha icon dark-blue palette."""
    return gr.themes.Soft(
        primary_hue="slate",
        secondary_hue="slate",
        neutral_hue="slate",
        text_size="md",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "SFMono-Regular", "monospace"],
    ).set(
        body_background_fill="#EEF2F5",
        body_background_fill_dark="#121518",
        background_fill_primary="#FFFFFF",
        background_fill_primary_dark="#1A1E23",
        background_fill_secondary="#F6F8FA",
        background_fill_secondary_dark="#15181C",
        block_background_fill="#FFFFFF",
        block_background_fill_dark="#1A1E23",
        block_label_background_fill="#FFFFFF",
        block_label_background_fill_dark="#1A1E23",
        block_label_text_color="#1B3B59",
        block_label_text_color_dark="#D6E0EA",
        body_text_color="#1E1E1E",
        body_text_color_dark="#ECEFF2",
        body_text_color_subdued="#5A6672",
        body_text_color_subdued_dark="#98A4B0",
        border_color_primary="#D6DEE6",
        border_color_primary_dark="#2A313A",
        input_background_fill="#FFFFFF",
        input_background_fill_dark="#20252B",
        slider_color="#1B3B59",
        slider_color_dark="#4A89B8",
        button_primary_background_fill="#1B3B59",
        button_primary_background_fill_hover="#1C6B75",
        button_primary_background_fill_dark="#1B3B59",
        button_primary_background_fill_hover_dark="#1C6B75",
        button_primary_text_color="#FFFFFF",
        button_primary_text_color_dark="#FFFFFF",
        button_secondary_background_fill="#EBF0F5",
        button_secondary_background_fill_hover="#DCE5EE",
        button_secondary_background_fill_dark="#252D36",
        button_secondary_background_fill_hover_dark="#303B47",
        button_secondary_text_color="#1B3B59",
        button_secondary_text_color_dark="#ECEFF2",
        button_secondary_border_color="#B8C7D6",
        button_secondary_border_color_dark="#3D4B59",
        color_accent="#FA7413",
    )


def load_model_choices() -> list[str]:
    """Load available models from the registry."""
    models = get_available_models()
    choices = [item if isinstance(item, str) else item["name"] for item in models if isinstance(item, str) or (isinstance(item, dict) and item.get("name"))]

    if not choices:
        raise RuntimeError("No available Gemini models found.")

    return choices


def get_file_path(file_data: Any) -> str | None:
    """Extract a file path from Gradio's file representation."""
    if isinstance(file_data, str):
        return file_data

    if isinstance(file_data, dict):
        return file_data.get("path") or file_data.get("name")

    return getattr(file_data, "path", None)


def build_user_message(message: dict[str, Any] | None) -> str | list[Any]:
    """Convert multimodal textbox input into chatbot-compatible content."""
    if not message:
        return ""

    content: list[Any] = []
    text = (message.get("text") or "").strip()

    for file_data in message.get("files") or []:
        path = get_file_path(file_data)
        if path:
            content.append({"path": str(path)})

    if text:
        content.append(text)

    if not content:
        return ""

    return content[0] if len(content) == 1 else content


def _conversation_title(history: list[dict[str, Any]]) -> str:
    """Derive a short sidebar title from the first user message."""
    for entry in history:
        if entry.get("role") != "user":
            continue
        content = entry.get("content", "")
        if isinstance(content, str) and content.strip():
            text = content.strip()
        elif isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str) and item.strip():
                    parts.append(item.strip())
                elif isinstance(item, dict) and isinstance(item.get("text"), str) and item["text"].strip():
                    parts.append(item["text"].strip())
            text = " ".join(parts) if parts else "Attachment"
        else:
            text = "Conversation"
        return (text[:36] + "...") if len(text) > 36 else text
    return "New conversation"


def _save_to_store(
    store: dict[str, dict[str, Any]] | None,
    active_id: str | None,
    history: list[dict[str, Any]] | None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Persist the active conversation into the session store if non-empty."""
    store = dict(store or {})
    conv_id = active_id or str(uuid.uuid4())
    if history:
        store[conv_id] = {"title": _conversation_title(history), "messages": list(history)}
    return store, conv_id


def _history_choices(store: dict[str, dict[str, Any]]) -> list[tuple[str, str]]:
    """Build (label, id) pairs for the sidebar conversation selector (newest first)."""
    return [(item["title"], conv_id) for conv_id, item in reversed(list(store.items()))]


def start_new_chat(store: dict[str, dict[str, Any]] | None, active_id: str | None, history: list[dict[str, Any]] | None):
    """Save the current chat to history and open a fresh conversation."""
    store, _ = _save_to_store(store, active_id, history)
    new_id = str(uuid.uuid4())
    return [], "", store, new_id, gr.Radio(choices=_history_choices(store), value=None)


def select_conversation(selected_id: str | None, store: dict[str, dict[str, Any]] | None, active_id: str | None, history: list[dict[str, Any]] | None):
    """Save the current chat and switch to the selected historical conversation."""
    store, _ = _save_to_store(store, active_id, history)
    if not selected_id or selected_id not in store:
        return history or [], "", store, active_id, gr.Radio(choices=_history_choices(store), value=selected_id)

    selected = store[selected_id]
    return list(selected["messages"]), f"Loaded: {selected['title']}", store, selected_id, gr.Radio(choices=_history_choices(store), value=selected_id)


def handle_feedback(data: gr.LikeData) -> None:
    """Log user feedback (like, dislike, or flag) on a chat message."""
    logger.info("Message feedback | index=%s | liked=%s", data.index, data.liked)


def chat(
    message: dict[str, Any] | None,
    history: list[dict[str, Any]] | None,
    model_name: str,
    max_output_tokens: int,
    store: dict[str, dict[str, Any]] | None,
    active_id: str | None,
):
    """Process a conversation, stream the assistant response, and save to history."""
    history = list(history or [])
    user_content = build_user_message(message)

    if not user_content:
        yield history, gr.MultimodalTextbox(interactive=True), "", store or {}, active_id, gr.Radio(choices=_history_choices(store or {}), value=active_id)
        return

    history.append({"role": "user", "content": user_content})
    history.append({"role": "assistant", "content": ""})

    started = time.perf_counter()
    logger.info("Chat request received | model=%s", model_name)
    store, active_id = _save_to_store(store, active_id, history)
    choices = _history_choices(store)
    yield (
        history,
        gr.MultimodalTextbox(value=None, interactive=False),
        f"Generating with {model_name}...",
        store,
        active_id,
        gr.Radio(choices=choices, value=active_id),
    )

    try:
        for token in stream_response(history[:-1], model_name, max_output_tokens):
            history[-1]["content"] += token
            yield (
                history,
                gr.MultimodalTextbox(interactive=False),
                f"Generating with {model_name}...",
                store,
                active_id,
                gr.Radio(choices=choices, value=active_id),
            )

        if not history[-1]["content"]:
            history[-1]["content"] = "The model returned an empty response."

    except Exception as exc:
        logger.exception("Chat generation failed | model=%s", model_name)
        history[-1]["content"] = f"Request failed: {exc}"

    elapsed = time.perf_counter() - started
    store, active_id = _save_to_store(store, active_id, history)
    choices = _history_choices(store)
    logger.info("Chat response completed | model=%s | elapsed=%.2fs", model_name, elapsed)
    yield (
        history,
        gr.MultimodalTextbox(interactive=True),
        f"Responded in {elapsed:.2f}s · {model_name}",
        store,
        active_id,
        gr.Radio(choices=choices, value=active_id),
    )


def create_app() -> gr.Blocks:
    """Build the Gradio application."""
    models = load_model_choices()
    logger.info("Building Gradio UI | available_models=%s", len(models))

    avatar_pair = (
        str(USER_ICON_FILE) if USER_ICON_FILE.is_file() else None,
        str(ICON_FILE) if ICON_FILE.is_file() else None,
    )

    with gr.Blocks(title=APP_TITLE, fill_height=True) as demo:
        conversations_state = gr.State({})
        active_conv_id = gr.State(str(uuid.uuid4()))

        with gr.Sidebar(label="Conversations", open=True, width=260):
            history_selector = gr.Radio(choices=[], value=None, label="Recent chats", interactive=True, elem_id="history-selector")

        with gr.Column(elem_id="app-shell"):
            with gr.Row(elem_id="topbar"):
                logo_html = f'<img class="brand-logo" src="{ICON_DATA_URI}" alt="{APP_TITLE}" />' if ICON_DATA_URI else ""
                gr.HTML(
                    f'<div class="brand-wrap">{logo_html}<div class="brand-text"><h1>{APP_TITLE}</h1><p>AI Assistant · Powered by Gemini</p></div></div>',
                    elem_id="brand-header",
                )
                theme_toggle = gr.Button("Dark mode", variant="secondary", size="md", scale=0, min_width=120, elem_id="theme-toggle")
                new_chat = gr.Button("+ New chat", variant="primary", size="md", scale=0, min_width=125, elem_id="new-chat")

            with gr.Row(elem_id="toolbar"):
                model_selector = gr.Dropdown(
                    choices=models,
                    value=models[0],
                    label="Model",
                    filterable=True,
                    interactive=True,
                    scale=4,
                    elem_id="model-selector",
                )
                token_selector = gr.Slider(
                    minimum=256,
                    maximum=MAX_OUTPUT_TOKENS,
                    value=DEFAULT_MAX_OUTPUT_TOKENS,
                    step=256,
                    label="Maximum output tokens",
                    interactive=True,
                    scale=2,
                    elem_id="token-selector",
                )

            chatbot = gr.Chatbot(
                height=520,
                show_label=False,
                layout="bubble",
                avatar_images=avatar_pair,
                buttons=["copy", "copy_all"],
                feedback_options=("Like", "Dislike", "Flag"),
                elem_id="chatbot",
                placeholder=f"## {APP_TITLE}\nStart a conversation below.",
            )

            response_meta = gr.Markdown("", elem_id="response-meta")

            chat_input = gr.MultimodalTextbox(
                placeholder="Message Arivedha... (Enter to send, Shift+Enter for new line)",
                sources=CHAT_INPUT_SOURCES,
                file_types=CHAT_FILE_TYPES,
                file_count="multiple",
                lines=1,
                max_lines=8,
                show_label=False,
                container=True,
                interactive=True,
                autofocus=True,
                submit_btn=True,
                elem_id="composer",
            )

            gr.Markdown("Arivedha can make mistakes. Verify important information.", elem_id="footer-note")

        demo.load(fn=None, inputs=None, outputs=theme_toggle, js=INIT_CLIENT_JS, queue=False)
        theme_toggle.click(fn=None, inputs=None, outputs=theme_toggle, js=THEME_TOGGLE_JS, queue=False)
        chatbot.like(fn=handle_feedback, inputs=None, outputs=None, queue=False)
        chat_input.submit(
            fn=chat,
            inputs=[chat_input, chatbot, model_selector, token_selector, conversations_state, active_conv_id],
            outputs=[chatbot, chat_input, response_meta, conversations_state, active_conv_id, history_selector],
            api_name="chat",
        ).then(fn=None, inputs=None, outputs=None, js=FOCUS_COMPOSER_JS, queue=False)
        new_chat.click(
            fn=start_new_chat,
            inputs=[conversations_state, active_conv_id, chatbot],
            outputs=[chatbot, response_meta, conversations_state, active_conv_id, history_selector],
            queue=False,
        )
        history_selector.input(
            fn=select_conversation,
            inputs=[history_selector, conversations_state, active_conv_id, chatbot],
            outputs=[chatbot, response_meta, conversations_state, active_conv_id, history_selector],
            queue=False,
        )

    return demo


demo = create_app()


def main() -> None:
    """Queue and launch the Gradio application."""
    demo.queue(default_concurrency_limit=2)
    demo.launch(
        theme=build_theme(),
        css_paths=STYLES_FILE,
        favicon_path=FAVICON_FILE if FAVICON_FILE.is_file() else None,
    )


if __name__ == "__main__":
    main()

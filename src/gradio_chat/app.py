from __future__ import annotations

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
ICON_FILE = ASSETS_DIR / "arivedha_blk-icon-512.png"

THEME_INIT_JS = """
() => {
    const saved = localStorage.getItem("gradio_chat_theme");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const isDark = saved ? saved === "dark" : prefersDark;
    document.body.classList.toggle("dark", isDark);
    return isDark ? "Light mode" : "Dark mode";
}
"""

THEME_TOGGLE_JS = """
() => {
    const isDark = document.body.classList.toggle("dark");
    localStorage.setItem("gradio_chat_theme", isDark ? "dark" : "light");
    return isDark ? "Light mode" : "Dark mode";
}
"""


def build_theme() -> gr.themes.Soft:
    """Create the Gradio Soft theme with Inter fonts and light/dark tokens."""
    return gr.themes.Soft(
        primary_hue="stone",
        secondary_hue="stone",
        neutral_hue="slate",
        text_size="md",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "SFMono-Regular", "monospace"],
    ).set(
        body_background_fill="#F7F6F2",
        body_background_fill_dark="#161615",
        background_fill_primary="#FFFFFF",
        background_fill_primary_dark="#1F1F1D",
        background_fill_secondary="#F7F6F2",
        background_fill_secondary_dark="#161615",
        block_background_fill="#FFFFFF",
        block_background_fill_dark="#1F1F1D",
        body_text_color="#292824",
        body_text_color_dark="#ECEBE4",
        body_text_color_subdued="#77736A",
        body_text_color_subdued_dark="#9E9B92",
        border_color_primary="#E3E0D8",
        border_color_primary_dark="#2E2D29",
        input_background_fill="#FFFFFF",
        input_background_fill_dark="#242422",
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


def chat(message: dict[str, Any] | None, history: list[dict[str, Any]] | None, model_name: str, max_output_tokens: int):
    """Process a conversation and stream the assistant response."""
    history = list(history or [])
    user_content = build_user_message(message)

    if not user_content:
        yield history, gr.MultimodalTextbox(interactive=True)
        return

    history.append({"role": "user", "content": user_content})
    history.append({"role": "assistant", "content": ""})

    logger.info("Chat request received | model=%s", model_name)
    yield history, gr.MultimodalTextbox(value=None, interactive=False)

    try:
        for token in stream_response(history[:-1], model_name, max_output_tokens):
            history[-1]["content"] += token
            yield history, gr.MultimodalTextbox(interactive=False)

        if not history[-1]["content"]:
            history[-1]["content"] = "The model returned an empty response."

    except Exception as exc:
        logger.exception("Chat generation failed | model=%s", model_name)
        history[-1]["content"] = f"Request failed: {exc}"

    logger.info("Chat response completed | model=%s", model_name)
    yield history, gr.MultimodalTextbox(interactive=True)


def create_app() -> gr.Blocks:
    """Build the Gradio application."""
    models = load_model_choices()
    logger.info("Building Gradio UI | available_models=%s", len(models))

    with gr.Blocks(title=APP_TITLE, fill_height=True) as demo:
        with gr.Column(elem_id="app-shell"):
            with gr.Row(elem_id="topbar"):
                if ICON_FILE.is_file():
                    gr.Image(
                        value=str(ICON_FILE),
                        show_label=False,
                        container=False,
                        interactive=False,
                        buttons=[],
                        width=36,
                        height=36,
                        scale=0,
                        min_width=36,
                        elem_id="brand-icon",
                    )
                gr.Markdown(f"# {APP_TITLE}", elem_id="app-title")
                theme_toggle = gr.Button("Dark mode", variant="secondary", size="sm", scale=0, min_width=110, elem_id="theme-toggle")
                new_chat = gr.Button("New chat", variant="secondary", size="sm", scale=0, min_width=110, elem_id="new-chat")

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
                avatar_images=(None, str(ICON_FILE)) if ICON_FILE.is_file() else None,
                elem_id="chatbot",
                placeholder=f"## {APP_TITLE}\nStart a conversation below.",
            )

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

            gr.Markdown("Gemini can make mistakes. Verify important information.", elem_id="footer-note")

        demo.load(fn=None, inputs=None, outputs=theme_toggle, js=THEME_INIT_JS, queue=False)
        theme_toggle.click(fn=None, inputs=None, outputs=theme_toggle, js=THEME_TOGGLE_JS, queue=False)
        chat_input.submit(fn=chat, inputs=[chat_input, chatbot, model_selector, token_selector], outputs=[chatbot, chat_input], api_name="chat")
        new_chat.click(fn=list, outputs=chatbot, queue=False)

    return demo


demo = create_app()


def main() -> None:
    """Queue and launch the Gradio application."""
    demo.queue(default_concurrency_limit=2)
    demo.launch(
        theme=build_theme(),
        css_paths=STYLES_FILE,
        favicon_path=ICON_FILE if ICON_FILE.is_file() else None,
    )


if __name__ == "__main__":
    main()

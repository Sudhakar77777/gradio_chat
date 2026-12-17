
from __future__ import annotations

from typing import Any

import gradio as gr

from gradio_chat.agent import DEFAULT_MAX_OUTPUT_TOKENS, stream_response
from gradio_chat.config import logger
from gradio_chat.models import get_available_models


APP_TITLE = "Gradio Chat"
MAX_OUTPUT_TOKENS = 8192
CHAT_INPUT_SOURCES = ["upload", "microphone"]
CHAT_FILE_TYPES = ["image", "audio", "video", ".pdf", ".txt"]

CSS = """
:root {
    color-scheme: light;
    --app-bg: #F7F6F2;
    --surface: #FFFFFF;
    --text: #292824;
    --muted: #77736A;
    --border: #E3E0D8;
    --user-bg: #EAE7DF;
    --accent: #292824;
}

body, .gradio-container, .main {
    background: var(--app-bg) !important;
    color: var(--text) !important;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
    max-width: 100% !important;
    min-height: 100vh !important;
}

#app-shell {
    width: min(1200px, calc(100% - 64px));
    min-height: 100vh;
    margin: 0 auto;
    padding: 28px 0 20px;
    gap: 0;
}

#topbar {
    align-items: center;
    border-bottom: 1px solid var(--border);
    padding-bottom: 20px;
    margin-bottom: 20px;
}

#app-title {
    color: var(--text) !important;
    font-size: 28px !important;
    font-weight: 700 !important;
}

#toolbar {
    gap: 18px;
    align-items: end;
    margin-bottom: 20px;
}

#model-selector, #token-selector {
    min-width: 0;
}

#model-selector input, #model-selector [role="combobox"],
#token-selector input {
    font-size: 15px !important;
}

#chatbot {
    background: transparent !important;
    border: none !important;
    flex: 1 1 auto !important;
    min-height: 420px !important;
}

#chatbot .message {
    font-size: 16px !important;
    line-height: 1.75 !important;
}

#composer {
    width: min(900px, 100%);
    margin: 18px auto 0;
}

#composer textarea {
    font-size: 16px !important;
    line-height: 1.6 !important;
    padding: 14px !important;
}

#footer-note {
    color: var(--muted) !important;
    font-size: 12px !important;
    text-align: center;
    margin-top: 14px;
}

@media (max-width: 700px) {
    #app-shell {
        width: calc(100% - 24px);
        padding-top: 12px;
    }

    #toolbar {
        flex-direction: column;
        align-items: stretch;
    }

    #chatbot {
        min-height: 350px !important;
    }
}
"""


def load_model_choices() -> list[str]:
    """Load available models from the registry."""
    models = get_available_models()
    choices = [
        item if isinstance(item, str) else item["name"]
        for item in models
        if isinstance(item, str) or isinstance(item, dict) and item.get("name")
    ]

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

    content = []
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


def chat(
    message: dict[str, Any] | None,
    history: list[dict[str, Any]] | None,
    model_name: str,
    max_output_tokens: int,
):
    """Process a conversation and stream the assistant response."""
    history = list(history or [])
    user_content = build_user_message(message)

    if not user_content:
        yield history, gr.MultimodalTextbox(interactive=True)
        return

    history.append({"role": "user", "content": user_content})
    history.append({"role": "assistant", "content": ""})

    logger.info("Chat request received | model=%s", model_name)

    yield history, gr.MultimodalTextbox(interactive=False)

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

    with gr.Blocks(fill_height=True) as demo:
        with gr.Column(elem_id="app-shell"):
            with gr.Row(elem_id="topbar"):
                gr.Markdown(f"# {APP_TITLE}", elem_id="app-title")
                new_chat = gr.Button("New chat", variant="secondary", size="lg")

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
                height=560,
                show_label=False,
                layout="bubble",
                elem_id="chatbot",
                placeholder="Ask Gemini anything. Start a conversation below.",
            )

            chat_input = gr.MultimodalTextbox(
                placeholder="Message Gemini...",
                sources=CHAT_INPUT_SOURCES,
                file_types=CHAT_FILE_TYPES,
                file_count="multiple",
                lines=2,
                max_lines=8,
                show_label=False,
                container=True,
                interactive=True,
                autofocus=True,
                submit_btn=True,
                elem_id="composer",
            )

            gr.Markdown(
                "Gemini can make mistakes. Verify important information.",
                elem_id="footer-note",
            )

        chat_input.submit(
            fn=chat,
            inputs=[chat_input, chatbot, model_selector, token_selector],
            outputs=[chatbot, chat_input],
            api_name="chat",
        )

        new_chat.click(
            fn=lambda: [],
            outputs=chatbot,
            queue=False,
        )

    return demo


def main() -> None:
    """Create, queue, and launch the Gradio application."""
    app = create_app()
    app.queue(default_concurrency_limit=2)
    app.launch(
        theme=gr.themes.Soft(
            primary_hue="stone",
            secondary_hue="stone",
            neutral_hue="slate",
        ),
        css=CSS,
    )


if __name__ == "__main__":
    main()

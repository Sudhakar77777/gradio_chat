from __future__ import annotations

import base64
import mimetypes
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from gradio_chat.config import logger
from gradio_chat.models import get_model_config, validate_model

DEFAULT_MAX_OUTPUT_TOKENS = 1024
MAX_OUTPUT_TOKENS = 8192
MAX_FILE_SIZE = 20 * 1024 * 1024


@lru_cache(maxsize=16)
def get_chat_model(model_name: str, max_output_tokens: int) -> ChatGoogleGenerativeAI:
    """Create and cache a configured Gemini chat model."""
    token_limit = max(1, min(max_output_tokens, MAX_OUTPUT_TOKENS))
    config = get_model_config(model_name)
    logger.info("Initializing chat model | model=%s | max_tokens=%s", model_name, token_limit)

    return ChatGoogleGenerativeAI(
        model=model_name,
        max_output_tokens=token_limit,
        temperature=config["temperature"],
        top_p=config["top_p"],
        top_k=config["top_k"],
        max_retries=1,
    )


def _get_file_path(file_data: Any) -> Path:
    """Resolve a Gradio file value into a local path."""
    if isinstance(file_data, dict):
        file_path = file_data.get("path") or file_data.get("name")
    elif isinstance(file_data, str):
        file_path = file_data
    else:
        file_path = getattr(file_data, "path", None)

    if not file_path:
        raise ValueError("Unable to resolve uploaded file path.")

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Uploaded file not found: {path.name}")

    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError(f"File exceeds the {MAX_FILE_SIZE // (1024 * 1024)} MB limit.")

    return path


def _file_content(file_data: Any) -> dict[str, Any]:
    """Convert an uploaded file into a LangChain-compatible media block."""
    path = _get_file_path(file_data)
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")

    if mime_type.startswith("image/"):
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
        }

    return {
        "type": "file",
        "source_type": "base64",
        "mime_type": mime_type,
        "data": encoded,
    }


def _message_content(content: Any) -> str | list[dict[str, Any]]:
    """Convert Gradio message content into LangChain content blocks."""
    if isinstance(content, str):
        return content

    if isinstance(content, dict) and content.get("path"):
        return [_file_content(content)]

    if not isinstance(content, list):
        return str(content or "")

    blocks = []

    for item in content:
        if isinstance(item, str):
            if item.strip():
                blocks.append({"type": "text", "text": item})
        elif isinstance(item, dict) and item.get("text"):
            if str(item["text"]).strip():
                blocks.append({"type": "text", "text": str(item["text"])})
        elif isinstance(item, dict) and item.get("path") or hasattr(item, "path"):
            blocks.append(_file_content(item))

    return blocks or ""


def build_messages(history: list[dict[str, Any]]) -> list[Any]:
    """Convert Gradio conversation history into LangChain messages."""
    messages = []

    for entry in history:
        role = entry.get("role")
        content = entry.get("content", "")

        if role == "user":
            messages.append(HumanMessage(content=_message_content(content)))
        elif role == "assistant":
            messages.append(AIMessage(content=_message_content(content)))

    return messages


def _chunk_text(chunk: Any) -> str:
    """Extract text from a LangChain streaming chunk."""
    content = getattr(chunk, "content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "".join(item.get("text", "") for item in content if isinstance(item, dict))

    return ""


def stream_response(
    history: list[dict[str, Any]],
    model_name: str,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> Iterator[str]:
    """Stream a response for the supplied conversation history."""
    if not history:
        return

    if not validate_model(model_name):
        raise ValueError(f"Model is not available: {model_name}")

    messages = build_messages(history)
    model = get_chat_model(model_name, max_output_tokens)

    logger.info("Generating response | model=%s | history=%s", model_name, len(messages))

    try:
        for chunk in model.stream(messages):
            text = _chunk_text(chunk)

            if text:
                yield text

        logger.info("Response completed | model=%s", model_name)

    except Exception:
        logger.exception("Response generation failed | model=%s", model_name)
        raise

# `arivedha_chat_ui` — Project Scope & Architecture Document

## 1. Background & Purpose

The `gradio_chat` repository was built to explore **Gradio 6 + LangChain** for multimodal chat applications. It currently includes a polished UI shell (custom theming, light/dark mode, multimodal file uploads, browser-based voice recording, and in-session conversation history), but the UI (`src/gradio_chat/app.py`) is tightly coupled to:
- The Gemini agent implementation (`src/gradio_chat/agent.py`)
- The local Gemini model discovery/registry (`src/gradio_chat/models.py`, `data/*.json`)
- Hardcoded Arivedha/Gemini branding and configuration

**Goal:** Extract the UI layer into a standalone, installable Python package—**`arivedha_chat_ui`**—in its own repository so that any new LangChain/LangGraph agent project can install it (`uv add arivedha-chat-ui`) and get a production-ready multimodal chat UI out of the box, without copying files across repositories.

`gradio_chat` will remain intact as a working reference application.

---

## 2. Core Architectural Decisions

| Area | Decision | Rationale |
| :--- | :--- | :--- |
| **Repository Strategy** | New standalone repository (`arivedha_chat_ui`) | Keeps `gradio_chat` as an unbroken reference app; gives the UI package clean versioning, dependencies, and release history. |
| **Backend Contract** | Align directly with `langchain-core` (`BaseMessage`, `Runnable`) — **no adapter layer** | All target agent projects use LangChain/LangGraph. Aligning directly on `langchain-core` avoids unnecessary translation classes while staying completely provider-agnostic. |
| **Configuration Style** | Python `@dataclass` for `ChatUIConfig` | Handles `Path`, `Callable`, `gr.Theme`, and optional callbacks cleanly without serialization boilerplate. (Pydantic can still be used if strict schema validation is needed for external config files later.) |
| **Inversion of Control** | UI accepts an agent (`Runnable` or streaming callable) + `ChatUIConfig` | The UI never imports `google-genai`, `langchain-google-genai`, or any model registry. |
| **Multimodal Normalization** | Owned by `arivedha_chat_ui` | Gradio's `MultimodalTextbox` / `Chatbot` representations (`{"path": ...}`, `FileData`, text blocks) are normalized into standard LangChain `HumanMessage` / `AIMessage` content blocks inside the UI package. |

---

## 3. Expectations & Out-of-the-Box Capabilities

Any agent project installing `arivedha_chat_ui` should get the following features immediately:

1. **Gradio 6 Chat Shell**
   - `gr.Blocks` layout with `gr.Chatbot` (bubble layout, copy/copy_all, avatars, feedback options) and `gr.MultimodalTextbox`.
   - Streaming response rendering with elapsed-time metadata (`response_meta`).
2. **Multimodal Input**
   - Support for text + multiple file attachments (`image`, `audio`, `video`, `.pdf`, `.txt`, configurable via `ChatUIConfig`).
   - File size validation (`max_file_size_mb`, default 20 MB) and base64 content-block conversion (`image_url` / `file`) compatible with LangChain chat models.
3. **Browser Voice Recording**
   - Built-in microphone enumeration, device selector + refresh button, and `MediaRecorder` + WAV encoding (`app.js`), with automatic submission via the hidden voice bridge.
   - Configurable (`enable_voice=True/False`).
4. **Theming & Branding**
   - Custom `gr.themes.Soft` palette with light/dark mode toggle persisted in `localStorage`.
   - Configurable `title`, `subtitle`, `logo_path`, `favicon_path`, `user_avatar_path`, `placeholder`, and optional `extra_css`.
5. **Conversation Management**
   - Sidebar with `+ New chat` and `Recent chats` history selector.
   - Default in-memory `gr.State` store, abstracted behind a `ConversationStore` protocol so agents with real persistence (e.g., SQLite or LangGraph thread checkpointers) can plug in their own store.
6. **Optional Model & Generation Controls**
   - Optional model dropdown (`models: list[tuple[str, str]] | Callable[[], list[tuple[str, str]]] | None`). If `None`, the model selector is hidden (useful for single-agent/LangGraph apps).
   - Optional `max_output_tokens` slider (or disabled when managed by the agent).
7. **Feedback Hook**
   - Optional `on_feedback` callback invoked when a user clicks Like / Dislike / Flag on a message.

---

## 4. Proposed Package Structure

```text
arivedha_chat_ui/
├── pyproject.toml
├── README.md
└── src/
    └── arivedha_chat_ui/
        ├── __init__.py       # Public exports: create_app, launch_app, ChatUIConfig, ConversationStore
        ├── app.py            # Gradio Blocks builder, event wiring, streaming loop
        ├── config.py         # ChatUIConfig dataclass & defaults
        ├── messages.py       # Gradio <-> LangChain BaseMessage multimodal conversion
        ├── store.py          # ConversationStore protocol + default InMemoryStore
        ├── theme.py          # Default Soft theme builder & asset URI helpers
        └── assets/
            ├── app.js
            ├── styles.css
            ├── default-icon.png
            ├── default-favicon.png
            └── default-user-avatar.png
```

---

## 5. Dependencies & Packaging

### Runtime Dependencies (Minimal)
- `python >= 3.13`
- `gradio >= 6.33.1`
- `langchain-core >= 1.0.0` *(provider-agnostic message and `Runnable` abstractions only)*

### Explicitly Excluded from Runtime Dependencies
- No LLM provider SDKs (`google-genai`, `langchain-google-genai`, `openai`, `anthropic`, etc.)
- No `python-dotenv` (environment loading belongs to the host agent app)

### Build & Asset Packaging
- Build backend: `uv_build` (consistent with `gradio_chat`).
- Static assets (`assets/app.js`, `assets/styles.css`, default PNG icons) must be packaged inside `src/arivedha_chat_ui/assets/` and resolved via `importlib.resources` (or package-relative `Path(__file__).parent / "assets"`) so they work reliably when installed from a wheel or Git URL.

### Development Dependencies
- `ruff` (linting & import sorting)
- `pre-commit`
- `pytest` (unit tests for `messages.py`, `store.py`, `config.py`, and app smoke creation)

---

## 6. Target Consumer Experience

A new LangChain or LangGraph agent project should be able to integrate the UI in a few lines:

```python
from langchain_google_genai import ChatGoogleGenerativeAI
from arivedha_chat_ui import ChatUIConfig, create_app, launch_app

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")

app = create_app(
    agent=llm,  # Any LangChain Runnable or streaming callable
    config=ChatUIConfig(
        title="My Agent",
        subtitle="Powered by LangChain",
        models=[("Gemini 3.5 Flash", "gemini-3.5-flash")],
    ),
)

launch_app(app)
```

---

## 7. Assumptions

1. **Python 3.13+ & `uv`**: All downstream agent projects use Python 3.13+ and `uv` for dependency management.
2. **Gradio 6 Compatibility**: The UI targets Gradio 6 (`gr.Chatbot`, `gr.MultimodalTextbox`, `gr.Sidebar`) and relies on Gradio's message dictionary format (`{"role": ..., "content": ...}`).
3. **LangChain Standard Content Blocks**: Downstream LangChain models/graphs accept standard `HumanMessage` / `AIMessage` content blocks (`text`, `image_url`, `file` with base64 data).
4. **Single-Process / Session Scope by Default**: Unless a custom `ConversationStore` is provided, conversation history is scoped to the active Gradio browser session (`gr.State`).

---

## 8. Open Questions & Future Enhancements (Post-MVP)

1. **Async Streaming (`astream`)**: Should `create_app` support async `Runnable.astream` / `async def` handlers out of the box (important for LangGraph agents)? *(Recommended: yes, support both sync and async streaming.)*
2. **Dynamic Agent Parameters**: How should downstream agents pass runtime options (e.g., `model`, `max_output_tokens`, `temperature`, `thread_id`)—via LangChain `RunnableConfig(configurable=...)` or a typed context argument?
3. **Rich Streaming Events**: Beyond plain text tokens, will future agents need UI rendering for tool calls, intermediate reasoning steps, or structured status updates?
4. **Host Integration**: Once `arivedha_chat_ui` v0.1.0 is built, consider creating a branch or example in `gradio_chat` to verify it as the first real consumer.

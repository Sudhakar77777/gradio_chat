# Gradio Chat

<p align="center">
  <img
    src="src/gradio_chat/assets/arivedha_dark-icon-512.png"
    alt="Arivedha Chat Logo"
    width="110"
  />
</p>

<h3 align="center">A LangChain + Gradio Learning Project</h3>

<p align="center">
  Build modern, multimodal AI chat applications with Python.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Gradio-6-F97316?logo=gradio&logoColor=white" alt="Gradio" />
  <img src="https://img.shields.io/badge/LangChain-Integration-1C3C3C?logo=chainlink&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white" alt="Google Gemini" />
</p>

<p align="center">
  <strong>Sponsored by <a href="https://www.arivedha.us/">Arivedha</a></strong>
</p>

---

Welcome! Curious about **LangChain** and how to build a polished, multimodal chat interface around it?

**Arivedha Chat** is a hands-on Python reference project demonstrating how to combine **LangChain**, **Google Gemini**, and **Gradio 6** to build an interactive AI chat application.

It brings together practical AI application development concepts, including:

- **Streaming responses** for real-time conversational experiences.
- **Multimodal inputs** with file, image, and PDF uploads.
- **Voice input** through browser-based audio recording.
- **Light and dark themes** for a customizable interface.
- **Session-based chat history** for conversational continuity.

Whether you're exploring LangChain for the first time or experimenting with Gradio-based AI interfaces, this project provides a working foundation to learn from and extend.

## Features

- Real-time streaming AI responses.
- File, image, and PDF uploads.
- Browser-based voice recording.
- Light and dark theme support.
- Session-based conversational history.
- Google Gemini integration through LangChain.

---

## Preview

<p align="center">
  <img src="assets/arivedha-chat-screenshot.jpg" alt="Arivedha Chat UI" width="860" />
</p>

---

## Tech Stack

| Technology           | Version / Packages                    | Purpose                                                                          |
|----------------------|---------------------------------------|----------------------------------------------------------------------------------|
| **Python**           | 3.13+                                 | Application runtime                                                              |
| **Gradio**           | `gradio >= 6.33.1`                    | Interactive chat UI using Blocks, Chatbot, MultimodalTextbox, and custom theming |
| **LangChain**        | `langchain`, `langchain-google-genai` | LLM orchestration, `ChatGoogleGenerativeAI`, and multimodal message handling     |
| **Google Gemini**    | Google GenAI API                      | AI model inference and multimodal capabilities                                   |
| **Google GenAI SDK** | `google-genai`                        | Model listing and availability discovery                                         |
| **uv**               | —                                     | Python dependency and virtual environment management                             |
| **Ruff**             | —                                     | Python linting and import sorting                                                |
| **pre-commit**       | —                                     | Automated code quality checks and Git commit message validation                  |

---

## What You Will Learn Here

1. **Connecting Gradio 6 to LangChain** — Wiring `gr.Chatbot` and `gr.MultimodalTextbox` to a streaming LangChain `ChatGoogleGenerativeAI` backend.
2. **Multimodal Input Handling** — Converting Gradio's uploaded files (images, audio, video, PDFs, text) into LangChain `HumanMessage` content blocks (`image_url` and base64 `file` blocks).
3. **Browser Voice Recording in Gradio** — Using a small JavaScript bridge (`MediaRecorder` + WAV encoding) to record microphone audio and submit it into the chat pipeline.
4. **Model Discovery & Registry** — Probing available Gemini models via `google-genai` and caching their availability in JSON.
5. **Theming & Session State** — Customizing Gradio's `Soft` theme, persisting dark/light mode in `localStorage`, and managing multiple conversations in `gr.State`.

---

## High-Level Architecture

```mermaid
flowchart TD
    UI["app.py - Gradio 6 UI & Session State"]
    JS["assets/app.js - Theme & Voice Recorder"]
    AGENT["agent.py - LangChain ChatGoogleGenerativeAI"]
    MODELS["models.py - Model Registry"]
    CONFIG["config.py - Env, Logging & GenAI Client"]
    JSON["data/models.json & model_status.json"]
    DISCOVER["scripts/discover_models.py"]
    GOOGLE["Google GenAI API"]

    JS -->|"Base64 WAV audio / theme state"| UI
    UI -->|"Get available models"| MODELS
    MODELS --> JSON
    DISCOVER -->|"Probe generateContent"| GOOGLE
    DISCOVER -->|"Write availability"| JSON
    UI -->|"History + selected model + max tokens"| AGENT
    AGENT -->|"Validate model & get defaults"| MODELS
    AGENT -->|"Build HumanMessage / AIMessage & stream"| GOOGLE
    AGENT -->|"Stream text chunks"| UI
    CONFIG --> GOOGLE
```

---

## How Each Modality Works

### 1. Text Chat Workflow

When you type a message and press **Enter**, `app.py` appends the message to the conversation history, disables the composer while generating, and streams tokens back from LangChain's `model.stream(messages)`.

```mermaid
sequenceDiagram
    actor User
    participant UI as app.py (Gradio UI)
    participant Agent as agent.py (LangChain)
    participant Registry as models.py
    participant LLM as ChatGoogleGenerativeAI

    User->>UI: Type text and press Enter
    UI->>UI: build_user_message() + append user & empty assistant turn
    UI-->>User: Render user bubble + Generating...
    UI->>Agent: stream_response(history, model_name, max_output_tokens)
    Agent->>Registry: validate_model(model_name)
    Registry-->>Agent: True
    Agent->>Agent: build_messages() -> HumanMessage / AIMessage list
    Agent->>LLM: model.stream(messages)
    loop For each streaming chunk
        LLM-->>Agent: AIMessageChunk
        Agent-->>UI: yield text
        UI-->>User: Update assistant bubble live
    end
    UI->>UI: _save_to_store() in gr.State
    UI-->>User: Re-enable composer + show elapsed time
```

---

### 2. Image & File Attachment Workflow (PDF, Video, Audio, Text)

`gr.MultimodalTextbox` lets users attach multiple files (`image`, `audio`, `video`, `.pdf`, `.txt`) alongside text. Gradio stores uploaded files in a temporary local path and passes `{"path": "..."}` into Python. `agent.py` reads each file (up to **20 MB**), detects its MIME type, base64-encodes it, and wraps it in a LangChain-compatible content block.

```mermaid
sequenceDiagram
    actor User
    participant Composer as gr.MultimodalTextbox
    participant UI as app.py
    participant Agent as agent.py
    participant LLM as ChatGoogleGenerativeAI

    User->>Composer: Attach image/PDF/audio + optional text
    Composer->>UI: Submit files and text
    UI->>UI: build_user_message() -> path dicts + text
    UI->>Agent: stream_response(history, model_name, max_output_tokens)
    Agent->>Agent: _get_file_path() checks file exists and <= 20 MB
    Agent->>Agent: _file_content() guesses MIME type and base64-encodes
    alt Image MIME type (image/*)
        Agent->>Agent: Build image_url block with data URI
    else Other file types (.pdf, audio, video, .txt)
        Agent->>Agent: Build file block with base64 data & mime_type
    end
    Agent->>LLM: model.stream([HumanMessage(content=blocks)])
    LLM-->>UI: Stream text response
```

---

### 3. Voice Recording Workflow (Push-to-Talk)

Gradio's `MultimodalTextbox` does not natively provide a custom inline push-to-talk button that auto-submits a WAV clip into the same chat composer. To achieve a smooth "click mic → speak → click stop → auto-send" experience, this project uses a lightweight JavaScript-to-Gradio bridge in `src/gradio_chat/assets/app.js`:

```mermaid
sequenceDiagram
    actor User
    participant MicBtn as Mic Button (app.js)
    participant Browser as MediaRecorder & AudioContext
    participant Bridge as Hidden voice-payload & voice-submit
    participant UI as app.py (voice_chat)
    participant Agent as agent.py

    User->>MicBtn: Click microphone button
    MicBtn->>Browser: navigator.mediaDevices.getUserMedia(audio)
    Browser-->>MicBtn: Recording started (button turns orange)
    User->>MicBtn: Click stop button
    MicBtn->>Browser: recorder.stop()
    Browser->>Browser: decodeAudioData() -> encodeWav() (fallback to raw blob)
    Browser->>Bridge: Write base64 data URI to voice-payload & click voice-submit
    Bridge->>UI: Trigger voice_chat(audio_data_uri, ...)
    UI->>UI: _decode_audio_data_uri() -> temp .wav/.ogg/.m4a file
    UI->>Agent: Delegate to chat(files=[audio_path], text="")
    Agent-->>User: Stream text response to audio
```

---

## Why This App Uses Turn-Based Chat (Instead of 2-Way Live Voice)

You might wonder why voice here is **push-to-talk (audio-in → text-out)** rather than a **2-way real-time voice conversation (like a phone call)**. That is an intentional architectural choice based on how standard LangChain chat models and Gradio work:

1. **Model & API Dependencies**
   - Standard LangChain `ChatGoogleGenerativeAI` calls the `generateContent` / `streamGenerateContent` endpoints, which are **turn-based**: you send a complete message (text, image, or audio clip), and the model streams back **text tokens**.
   - True 2-way voice requires specialized **bidirectional multimodal live APIs** (such as the Gemini Live API) and models built for native audio-in/audio-out streaming, which bypass standard LangChain `BaseChatModel.stream()` abstractions.
2. **Transport & WebSocket Dependencies**
   - Full-duplex 2-way conversation requires **persistent bidirectional WebSockets or WebRTC** to continuously stream raw PCM audio frames in both directions, handle **Voice Activity Detection (VAD)**, and support **barge-in / interruption** when the user speaks over the assistant.
   - Standard Gradio `Blocks` event handlers operate over request/response + server-sent streaming updates, which map cleanly to turn-based chat without managing custom WebRTC/WebSocket audio pipelines.
3. **Text-to-Speech (TTS) Dependency**
   - Returning spoken audio from a text-streaming LLM would require an additional **TTS pipeline** (and audio playback queue in the browser), adding latency and extra service dependencies.

If you need real-time 2-way voice later, look into `gradio-webrtc` / `FastRTC` paired with the Gemini Live API rather than standard LangChain `ChatModel.stream()`.

---

## Project Structure

```text
gradio_chat/
├── pyproject.toml                  # Project metadata, dependencies (uv), ruff config
├── assets/
│   └── arivedha-chat-screenshot.jpg # README UI preview screenshot
├── data/
│   ├── models.json                 # Detailed model probe results
│   └── model_status.json           # Simplified available/unavailable status list
├── scripts/
│   ├── discover_models.py          # Parallel model availability tester (google-genai)
│   ├── list_models.py              # Print currently available models
│   └── check_commit_msg.py         # Conventional Commits hook helper
├── src/gradio_chat/
│   ├── __init__.py                 # Package entry point (main)
│   ├── app.py                      # Gradio 6 UI, theme, sidebar, voice & chat handlers
│   ├── agent.py                    # LangChain ChatGoogleGenerativeAI & multimodal conversion
│   ├── config.py                   # .env loading, logging, Google GenAI client
│   ├── models.py                   # Model registry loader & parameter defaults
│   ├── utils.py                    # @timeit decorator
│   └── assets/
│       ├── app.js                  # Theme persistence, mic enumeration, WAV voice recorder
│       ├── styles.css              # Custom styling & dark mode overrides
│       ├── arivedha_dark-icon-512.png
│       ├── favicon-32.png
│       └── user-avatar.png
└── tests/
    └── test_gemini.py              # Quick smoke test using google-genai directly
```

---

## Setup & Running the App

### Prerequisites
- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/)** (package & environment manager)
- A **Google Gemini API Key** (`GOOGLE_API_KEY` or `GEMINI_API_KEY` in a `.env` file at the project root)

### 1. Install dependencies
```bash
uv sync
```

### 2. Configure your API key
Create a `.env` file in the repository root:
```env
GOOGLE_API_KEY=your_api_key_here
```

### 3. (Optional) Refresh available Gemini models
If you want to probe which models your API key currently has access to:
```bash
uv run python scripts/discover_models.py
uv run python scripts/list_models.py
```

### 4. Launch the Gradio UI
```bash
uv run python -m gradio_chat.app
```
Or using the console script defined in `pyproject.toml`:
```bash
uv run gradio-chat
```
Then open the local URL printed in the terminal (by default `http://127.0.0.1:7860`).

---

## Learning Resources

If you are new to LangChain, Gradio, or Gemini, these official resources pair well with reading this codebase:

- **Gradio**
  - [Gradio Quickstart & Blocks Guide](https://www.gradio.app/guides/quickstart)
  - [Creating a Chatbot with Gradio (`gr.Chatbot` & `gr.MultimodalTextbox`)](https://www.gradio.app/guides/creating-a-chatbot-fast)
  - [Gradio Theming Guide](https://www.gradio.app/guides/theming-guide)
- **LangChain**
  - [LangChain Python Documentation](https://python.langchain.com/docs/introduction/)
  - [ChatGoogleGenerativeAI Integration Docs](https://python.langchain.com/docs/integrations/chat/google_generative_ai/)
  - [LangChain Multimodal Messages Guide](https://python.langchain.com/docs/how_to/multimodal_inputs/)
- **Google GenAI / Gemini**
  - [Google GenAI Python SDK (`google-genai`)](https://ai.google.dev/gemini-api/docs/libraries)
  - [Gemini API Models & Rate Limits](https://ai.google.dev/gemini-api/docs/models)
- **Tooling**
  - [uv Documentation](https://docs.astral.sh/uv/)
  - [Ruff Linter & Formatter](https://docs.astral.sh/ruff/)

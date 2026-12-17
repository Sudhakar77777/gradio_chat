# gradio_chat
Project to learn how to use Gradio UI for building chat application

## Architecture Diagram
```mermaid

flowchart TD
    UI["app.py - Gradio UI"]
    MODELS["models.py - Model Registry"]
    AGENT["agent.py - Gemini Agent"]
    CONFIG["config.py - Client and Settings"]
    GOOGLE["Google GenAI API"]
    JSON["data/model_status.json"]

    UI -->|"Get available models"| MODELS
    MODELS --> JSON
    UI -->|"Message + history + selected model"| AGENT
    AGENT -->|"Validate model / get parameters"| MODELS
    AGENT -->|"Use initialized client"| CONFIG
    CONFIG --> GOOGLE
    AGENT -->|"Stream response"| UI
```

## Project structure

src/gradio_chat/
    __init__.py
    app.py
    agent.py
    config.py
    models.py
    utils.py

scripts/
    discover_models.py

data/
    models.json
    model_status.json


## Tech Stack

- Gradio for UI
- Python 3.10+
- Google GenAI API for AI models
- JSON for model registry
- Markdown for documentation

## Setup

1. Install dependencies:

```bash
uv sync
```

## Running the app

```bash
uv run python -m gradio_chat.app
```

## Implementation decisions

Area
	

Decision

UI framework
	

Gradio 6 Blocks

Chat component
	

gr.Chatbot(type="messages")

Input
	

gr.MultimodalTextbox

Submission
	

Explicit .submit() event

Voice
	

Microphone source

Attachments
	

Multiple files

Backend
	

LangChain ChatGoogleGenerativeAI

Response
	

Streaming generator

History
	

Gradio message format, converted by agent

Styling
	

Custom theme + targeted CSS

Layout
	

Responsive, full-height


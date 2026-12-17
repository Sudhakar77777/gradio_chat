
import logging
import os

from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ==================================================
# Project paths
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = PROJECT_ROOT / "logs"

MODELS_FILE = DATA_DIR / "models.json"
MODEL_STATUS_FILE = DATA_DIR / "model_status.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# Environment
# ==================================================

load_dotenv(PROJECT_ROOT / ".env")

GOOGLE_API_KEY = (
    os.getenv("GOOGLE_API_KEY")
    or os.getenv("GEMINI_API_KEY")
)

APP_NAME = "gradio_chat"
APP_HOST = "127.0.0.1"
APP_PORT = 7860
DEBUG = os.getenv("DEBUG", "false").lower() == "true"


# ==================================================
# Logging
# ==================================================

LOG_LEVEL = (
    logging.DEBUG if DEBUG else logging.INFO
)

LOG_FILE = LOG_DIR / f"{APP_NAME}.log"

logger = logging.getLogger(APP_NAME)
logger.setLevel(LOG_LEVEL)
logger.propagate = False

if not logger.handlers:

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | "
        "%(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)


# ==================================================
# Google GenAI configuration
# ==================================================

API_TIMEOUT_MS = 30_000

gemini_client = None

if GOOGLE_API_KEY:

    gemini_client = genai.Client(
        api_key=GOOGLE_API_KEY,
        http_options=types.HttpOptions(
            timeout=API_TIMEOUT_MS,
        ),
    )

    logger.info("Google GenAI client initialized.")

else:
    logger.warning(
        "Google API key not configured. "
        "Set GOOGLE_API_KEY in .env."
    )


# ==================================================
# Model discovery settings
# ==================================================

MODEL_TEST_MAX_OUTPUT_TOKENS = 8
MODEL_TEST_WORKERS = 3

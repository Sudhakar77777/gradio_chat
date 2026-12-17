
import json
import logging

from copy import deepcopy

from gradio_chat.config import (
    MODELS_FILE,
    MODEL_STATUS_FILE,
)

logger = logging.getLogger(__name__)


# ==================================================
# Generation defaults
# ==================================================

MODEL_DEFAULTS = {
    "temperature": 1.0,
    "max_output_tokens": 2048,
    "top_p": 0.95,
    "top_k": 40,
}

# Add overrides only when a model requires different settings.
MODEL_OVERRIDES = {
    # "models/example-model": {
    #     "temperature": 0.7,
    #     "max_output_tokens": 4096,
    # },
}


# ==================================================
# Registry cache
# ==================================================

_model_registry = {}
_model_status = []
_registry_loaded = False


def _read_json(path, default):
    """Read a JSON file safely."""

    try:
        if not path.exists():
            logger.warning("Registry file not found: %s", path)
            return default

        return json.loads(path.read_text(encoding="utf-8"))

    except (json.JSONDecodeError, OSError):
        logger.exception("Failed to read registry: %s", path)
        return default


def refresh_model_registry() -> None:
    """Reload model information from disk."""

    global _model_registry, _model_status, _registry_loaded

    detailed = _read_json(
        MODELS_FILE,
        {"models": []},
    )

    status = _read_json(
        MODEL_STATUS_FILE,
        [],
    )

    _model_registry = {
        model["name"]: model
        for model in detailed.get("models", [])
        if model.get("name")
    }

    _model_status = [
        model
        for model in status
        if model.get("name")
    ]

    logger.info(
        "Model registry loaded: %d models, %d available",
        len(_model_registry),
        sum(
            model.get("type") == "available"
            for model in _model_status
        ),
    )
    _registry_loaded = True


def _ensure_registry_loaded() -> None:
    """Load registry on first access."""

    if not _registry_loaded:
        refresh_model_registry()


# ==================================================
# Public API
# ==================================================

def get_available_models() -> list[str]:
    """Return names of models marked as available."""

    _ensure_registry_loaded()

    return sorted(
        model["name"]
        for model in _model_status
        if model.get("type") == "available"
    )


def get_model_info(model_name: str) -> dict | None:
    """Return detailed information about a model."""

    _ensure_registry_loaded()

    model = _model_registry.get(model_name)

    return deepcopy(model) if model else None


def validate_model(model_name: str) -> bool:
    """Check whether a model is currently available."""

    return model_name in get_available_models()


def get_model_config(model_name: str) -> dict:
    """Return effective generation parameters for a model."""

    config = deepcopy(MODEL_DEFAULTS)

    config.update(
        MODEL_OVERRIDES.get(model_name, {})
    )

    return config


def get_model_status(model_name: str) -> str | None:
    """Return the latest recorded status of a model."""

    _ensure_registry_loaded()

    for model in _model_status:
        if model["name"] == model_name:
            return model.get("type")

    return None

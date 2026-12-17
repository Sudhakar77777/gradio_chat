import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

from google.genai import types

from gradio_chat.config import (
    MODEL_STATUS_FILE,
    MODEL_TEST_MAX_OUTPUT_TOKENS,
    MODEL_TEST_WORKERS,
    MODELS_FILE,
    gemini_client,
    logger,
)
from gradio_chat.utils import read_json, timeit

# ==================================================
# Constants
# ==================================================

TEST_PROMPT = "Reply OK"

SKIP_STATUSES = {
    "invalid_model",
    "interactions_api_only",
}


# ==================================================
# JSON helpers
# ==================================================


def save_json(path, data):
    """Write JSON atomically via a temporary file."""
    temp = path.with_suffix(".tmp")

    temp.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )

    temp.replace(path)


# ==================================================
# Error classification
# ==================================================


def classify_error(exc):
    """Map an API exception message to a normalized registry status."""
    message = str(exc)
    upper = message.upper()

    if "INTERACTIONS API" in upper:
        return "interactions_api_only"

    if "429" in upper or "RESOURCE_EXHAUSTED" in upper:
        return "resource_exhausted"

    if "503" in upper or "UNAVAILABLE" in upper:
        return "temporarily_unavailable"

    if "404" in upper or "NOT_FOUND" in upper:
        return "invalid_model"

    if "403" in upper or "PERMISSION_DENIED" in upper:
        return "permission_denied"

    if "TIMEOUT" in upper or "TIMED OUT" in upper:
        return "timeout"

    if "400" in upper or "INVALID_ARGUMENT" in upper:
        return "invalid_argument"

    return "failed"


# ==================================================
# Individual model test
# ==================================================


@timeit
def test_model(model):
    """Probe a single model with a minimal prompt and return its status record."""
    name = model.name

    logger.info("Testing %s", name)

    try:
        response = gemini_client.models.generate_content(
            model=name,
            contents=TEST_PROMPT,
            config=types.GenerateContentConfig(
                max_output_tokens=MODEL_TEST_MAX_OUTPUT_TOKENS,
            ),
        )

        status = "available"
        error = None
        response_has_text = bool(response.text)

    # Intentional boundary catch: probe failures across diverse SDK/HTTP errors are classified into registry statuses.
    except Exception as exc:  # noqa: BLE001
        status = classify_error(exc)
        error = str(exc)[:2000]
        response_has_text = False

        logger.warning(
            "Model %s | status=%s | error=%s",
            name,
            status,
            error,
        )

    return {
        "name": name,
        "type": status,
        "supported": status == "available",
        "last_tested": datetime.now(UTC).isoformat(),
        "response_has_text": response_has_text,
        "error": error,
    }


# ==================================================
# Registry persistence
# ==================================================


def persist_registry(registry):
    """Write both detailed (models.json) and simplified (model_status.json) registries."""
    records = []

    for name, item in registry.items():
        # Support the previous JSON schema.
        if "type" not in item:
            item["type"] = item.get("status", "unknown")

        item.setdefault("name", name)
        records.append(item)

    records.sort(key=lambda item: item["name"])

    detailed = {
        "provider": "google",
        "updated_at": datetime.now(UTC).isoformat(),
        "total_models": len(records),
        "total_available": sum(item.get("type") == "available" for item in records),
        "models": records,
    }

    simple = [
        {
            "name": item["name"],
            "type": item["type"],
        }
        for item in records
    ]

    save_json(MODELS_FILE, detailed)
    save_json(MODEL_STATUS_FILE, simple)


# ==================================================
# Discovery
# ==================================================


@timeit
def discover_models():
    """Fetch Gemini models, test eligible ones in parallel, and persist results."""
    if gemini_client is None:
        raise RuntimeError("Google GenAI client is not initialized.")

    logger.info("=" * 65)
    logger.info("Starting Gemini model discovery")

    # ----------------------------------------------
    # Load existing registry
    # ----------------------------------------------

    previous = read_json(
        MODELS_FILE,
        {"models": []},
    )

    registry = {item["name"]: item for item in previous.get("models", [])}

    logger.info(
        "Loaded %d previously discovered models",
        len(registry),
    )

    for item in previous.get("models", []):
        if "type" not in item:
            item["type"] = item.get("status", "unknown")

    # ----------------------------------------------
    # Fetch current model listing
    # ----------------------------------------------

    logger.info("Fetching available models...")

    models = list(gemini_client.models.list())

    logger.info("Google returned %d models", len(models))

    eligible = [model for model in models if "generateContent" in (getattr(model, "supported_actions", None) or [])]

    # ----------------------------------------------
    # Determine models requiring testing
    # ----------------------------------------------

    pending = []

    for model in eligible:
        previous_record = registry.get(model.name)

        if previous_record:
            previous_status = previous_record.get("type")

            if previous_status in SKIP_STATUSES:
                logger.info(
                    "Skipping %s (known status: %s)",
                    model.name,
                    previous_status,
                )

                continue

        pending.append(model)

    logger.info(
        "Eligible: %d | Skipped: %d | Pending: %d",
        len(eligible),
        len(eligible) - len(pending),
        len(pending),
    )

    if not pending:
        logger.info("No models require testing.")
        persist_registry(registry)
        return

    # ----------------------------------------------
    # Parallel testing
    # ----------------------------------------------

    completed = 0

    with ThreadPoolExecutor(
        max_workers=MODEL_TEST_WORKERS,
        thread_name_prefix="gemini-test",
    ) as executor:
        futures = {executor.submit(test_model, model): model for model in pending}

        for future in as_completed(futures):
            model = futures[future]

            try:
                result = future.result()

            # Intentional boundary catch: record unexpected worker failures without aborting the batch.
            except Exception as exc:  # noqa: BLE001
                logger.exception(
                    "Unexpected worker failure: %s",
                    model.name,
                )

                result = {
                    "name": model.name,
                    "type": "failed",
                    "supported": False,
                    "last_tested": datetime.now(UTC).isoformat(),
                    "response_has_text": False,
                    "error": str(exc)[:2000],
                }

            old_record = registry.get(model.name, {})

            result["test_count"] = old_record.get("test_count", 0) + 1

            result["first_seen"] = old_record.get("first_seen") or datetime.now(UTC).isoformat()

            registry[model.name] = result

            completed += 1

            logger.info(
                "Progress: %d/%d | %s | %s",
                completed,
                len(pending),
                model.name,
                result["type"],
            )

            # Persist every completed result (sequentially on the main thread via as_completed).
            persist_registry(registry)

    # ----------------------------------------------
    # Summary
    # ----------------------------------------------

    counts = {}

    for item in registry.values():
        status = item["type"]
        counts[status] = counts.get(status, 0) + 1

    logger.info("Discovery completed")
    logger.info("Status summary: %s", counts)
    logger.info("Detailed registry: %s", MODELS_FILE)
    logger.info("Simple registry: %s", MODEL_STATUS_FILE)
    logger.info("=" * 65)


# ==================================================
# Entry point
# ==================================================

if __name__ == "__main__":
    discover_models()

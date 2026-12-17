from gradio_chat.models import get_available_models


def main():
    """Print all models currently marked as available in the registry."""
    models = get_available_models()

    print(f"\nAvailable models: {len(models)}\n")

    for index, model in enumerate(models, start=1):
        print(f"{index:2}. {model}")


if __name__ == "__main__":
    main()

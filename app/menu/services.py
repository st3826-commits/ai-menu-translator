"""Connect API requests to menu recognition and translation."""
import os

from .translation import assist_menu


class ConfigurationError(Exception):
    pass


def require_provider(recognition=False):
    model_variable = "MENU_RECOGNITION_MODEL" if recognition else "MENU_ASSISTANT_MODEL"
    model = os.getenv(model_variable) or (os.getenv("MENU_ASSISTANT_MODEL") if recognition else None)
    if not os.getenv("GEMINI_API_KEY") or not model:
        raise ConfigurationError(
            f"Configure GEMINI_API_KEY and {model_variable} on the API server."
        )


def recognition_service(image_path):
    require_provider(recognition=True)
    from .recognition import recognize_menu
    return recognize_menu(image_path)


def assistant_service(menu, target_language, preferences):
    require_provider()
    return assist_menu(menu, target_language, preferences)

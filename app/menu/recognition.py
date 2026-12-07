import os
import json
from pathlib import Path

from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types

MODEL_NAME = "gemini-3.5-flash-lite"

MENU_PROMPT = """
You are a restaurant menu recognition assistant.

Extract all clearly readable menu items from this image.

Rules:
1. Preserve original dish names and descriptions.
2. Extract prices as shown, without currency symbols.
3. Identify currency only when explicitly indicated.
4. Do not translate dish names or descriptions.
5. Do not invent missing information.
6. Use null for missing or unreadable information.
7. Do not treat section headings as dishes.
8. Include separately priced menu extras and options.
9. Keep different portion sizes as separate entries when priced separately.

Return a JSON object with:
- language
- dishes:
  - dish_name
  - description
  - price
  - currency
"""

def recognize_menu(image_path):
    """Recognize menu items from a local image."""

    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured."
        )

    client = genai.Client(api_key=api_key)

    image_path = Path(image_path)

    with Image.open(image_path) as img:
        image = img.copy()

    response = client.models.generate_content(
        # Use the configured image model, or fall back to the text model.
        model=os.getenv("MENU_RECOGNITION_MODEL") or os.getenv("MENU_ASSISTANT_MODEL") or MODEL_NAME,
        contents=[MENU_PROMPT, image],
        config=types.GenerateContentConfig(
            response_mime_type="application/json"
        )
    )

    if not response.text:
        raise ValueError("Empty Gemini response.")

    result = json.loads(response.text)

    if not isinstance(result, dict):
        raise ValueError("Invalid response format.")

    if not isinstance(result.get("dishes"), list):
        raise ValueError("Missing dishes list.")

    required_fields = {
        "dish_name", "description", "price", "currency"
    }

    for dish in result["dishes"]:
        if not isinstance(dish, dict):
            raise ValueError("Invalid dish entry.")

        if not required_fields.issubset(dish):
            raise ValueError("Missing dish fields.")

    result["menu_id"] = image_path.stem

    return result

"""HTTP client for the menu API."""
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))


class APIError(Exception):
    pass


def api_request(method, path, **kwargs):
    base = os.getenv("MENU_API_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        response = requests.request(method, base + path, timeout=(5, 240), **kwargs)
    except requests.Timeout as exc:
        raise APIError("The API timed out. The server may still be processing; wait before retrying.") from exc
    except requests.RequestException as exc:
        raise APIError("Cannot reach the API. Start the FastAPI server and check MENU_API_URL.") from exc
    if not response.ok:
        try:
            detail = response.json().get("detail", "Request failed.")
        except ValueError:
            detail = "Request failed."
        if isinstance(detail, list):
            detail = "; ".join(f"{'.'.join(str(x) for x in e.get('loc', []))}: {e.get('msg', '')}" for e in detail)
        raise APIError(f"API {response.status_code}: {detail}")
    try:
        return response.json()
    except ValueError as exc:
        raise APIError("The API returned an unreadable response.") from exc

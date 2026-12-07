"""Menu upload, translation, and recommendation endpoints."""
import io
import json
import logging
import os
import tempfile
import warnings
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, APIRouter, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from .schemas import AssistRequest, AssistResult, Menu
from .services import ConfigurationError, assistant_service, recognition_service

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

router = APIRouter(tags=["Menu assistant"])


def get_recognizer():
    return recognition_service


def get_assistant():
    return assistant_service


def load_menus():
    return json.loads(Path(__file__).with_name("all_menus.json").read_text(encoding="utf-8"))


def provider_error(exc):
    if isinstance(exc, ConfigurationError):
        return HTTPException(status_code=503, detail=str(exc))
    # Avoid returning SDK messages that may contain request details or credentials.
    logger.warning("AI operation failed (%s)", type(exc).__name__)
    return HTTPException(status_code=502, detail="AI processing failed. Check model access and retry.")


@router.get("/health")
def health():
    """Liveness plus configuration presence; this does not verify model access."""
    key = bool(os.getenv("GEMINI_API_KEY"))
    return {
        "status": "ok",
        "translation_configured": key and bool(os.getenv("MENU_ASSISTANT_MODEL")),
        "recognition_configured": key and bool(
            os.getenv("MENU_RECOGNITION_MODEL") or os.getenv("MENU_ASSISTANT_MODEL")
        ),
    }


@router.get("/menus")
def list_menus():
    return [{"menu_id": m["menu_id"], "language": m.get("language"),
             "dish_count": len(m["dishes"]),
             "currencies": sorted({d["currency"] for d in m["dishes"] if d.get("currency")})}
            for m in load_menus()]


@router.get("/menus/{menu_id}", response_model=Menu)
def get_menu(menu_id: str):
    for menu in load_menus():
        if menu["menu_id"] == menu_id:
            return menu
    raise HTTPException(status_code=404, detail="Menu not found.")


@router.post("/recognize", response_model=Menu)
def recognize(file: Annotated[UploadFile, File()], recognizer=Depends(get_recognizer)):
    # A synchronous endpoint keeps the SDK and image work off the event loop.
    try:
        content = file.file.read(MAX_UPLOAD_BYTES + 1)
    finally:
        file.file.close()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload must be at most 10 MiB.")
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(content)) as image:
                if image.format not in {"JPEG", "PNG"}:
                    raise HTTPException(status_code=415, detail="Use a JPEG or PNG image.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="Image exceeds 20 million pixels.")
                suffix = ".png" if image.format == "PNG" else ".jpg"
                image.verify()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(status_code=413, detail="Image dimensions are too large.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise HTTPException(status_code=415, detail="The file is not a valid JPEG or PNG.") from exc

    with tempfile.TemporaryDirectory(prefix="menu-upload-") as folder:
        path = Path(folder) / ("menu" + suffix)
        path.write_bytes(content)
        try:
            result = recognizer(path)
            if isinstance(result, dict) and result.get("dishes") == []:
                raise HTTPException(status_code=422, detail="No readable dishes found. Try a clearer image.")
            return Menu.model_validate(result)
        except HTTPException:
            raise
        except Exception as exc:
            raise provider_error(exc) from exc


@router.post("/assist", response_model=AssistResult)
def assist(request: AssistRequest, assistant=Depends(get_assistant)):
    try:
        result = assistant(
            request.menu.model_dump(mode="json"), request.target_language,
            request.preferences.model_dump(mode="json"),
        )
        return AssistResult.model_validate(result)
    except Exception as exc:
        raise provider_error(exc) from exc

# AI Menu Translator & Food Assistant

Upload a menu, translate it, and get dish suggestions based on your preferences. You can also try one of the 22 sample menus.

The app adds menu tools to the existing course FastAPI server. The original course endpoints are still available.

## Docker

**Verified:** the image builds, both services start, and live menu requests return HTTP 200. The API container also passed all 30 tests. See `evidence/` for logs and actual responses.

Docker is the recommended way to run the complete project. You do not need to install Python packages on the host for this option. The first build needs internet access to download dependencies. Live recognition and translation also need internet access and a valid Gemini key.

1. Open a terminal in the extracted project folder.
2. Copy `.env.example` to `.env` and fill in the key. Never upload `.env` to GitHub.
3. Start Docker Desktop, then run:

```bash
docker compose config --quiet
docker compose build api
docker compose up -d --wait
docker compose ps
```

Wait until both services show **healthy**. Open the [app](http://127.0.0.1:8510) or [API docs](http://127.0.0.1:8010/docs). Do not run local servers on these ports at the same time. If needed, change `API_PORT` and `UI_PORT` in `.env`.

Run the tests inside the API container:

```bash
docker compose exec -T api /code/.venv/bin/python -m unittest discover -v
```

Check HTTP endpoints without making model calls:

```bash
python3 scripts/verify_deployment.py
```

To repeat the live upload, translation and budget tests using the included test image:

```bash
python3 scripts/verify_deployment.py --live --image evidence/deployment_test_menu.png
```

The verification script needs only Python's standard library. On systems where the command is `python`, use that instead of `python3`. It saves results in `evidence/`. Live tests use the key configured on the API server and may use API quota.

The test image is a synthetic menu with four dishes. It is an upload fixture, not the project's training dataset. The live test recognized its names, prices and currencies, translated the dishes into Spanish, and returned recommendations. A separate Menu 10 test checked a GBP 3.30 budget.

View logs or stop this project's services:

```bash
docker compose logs --tail 50 api frontend
docker compose down
```

The containers were tested on Docker Desktop with Linux ARM64 images on macOS Apple Silicon. The instructor should repeat the same build and request checks on their own machine; that machine has not been directly tested. No API key is included in this package or image.

## Optional Local Setup

Use Python 3.11 and uv. Open a terminal in this project folder and run:

```bash
uv sync --frozen --no-install-project
uv pip install --python .venv/bin/python https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.8.0/en_core_web_md-3.8.0-py3-none-any.whl
cp -n .env.example .env
```

Open `.env` in a text editor and add your key:

```dotenv
GEMINI_API_KEY=YOUR_API_KEY
MENU_ASSISTANT_MODEL=gemini-3.5-flash-lite
MENU_RECOGNITION_MODEL=gemini-3.5-flash-lite
MENU_API_URL=http://127.0.0.1:8010
```

Replace `YOUR_API_KEY` with a valid key. Keep `.env` out of Git.

## Run Without Docker

Start the API:

```bash
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

Open a second terminal in the same folder and start the page:

```bash
.venv/bin/python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8510 --server.headless true --browser.gatherUsageStats false
```

- [App](http://127.0.0.1:8510)
- [API docs](http://127.0.0.1:8010/docs)

Keep both terminals open. Press Ctrl+C to stop each service.

## Try the App

1. Load a sample menu or upload a clear JPEG/PNG image.
2. Choose a language and any preferences.
3. Click **Translate menu & discover dishes**.
4. View the results or download them as JSON.

Sample browsing works without a key. Translation and image recognition need a valid Gemini key. Budgets apply to each dish and use the menu's currency. If you enter an allergen, the app translates the menu but does not recommend dishes.

## Main Files

| File | Purpose |
|---|---|
| `app/main.py` | Starts FastAPI and connects the menu routes |
| `app/menu/api.py` | Menu endpoints and upload checks |
| `app/menu/schemas.py` | Request and response formats |
| `app/menu/services.py` | Connects the menu functions |
| `app/menu/recognition.py` | Reads menu images |
| `app/menu/translation.py` | Translates menus and recommends dishes |
| `app/menu/all_menus.json` | Sample menus |
| `streamlit_app.py` | App page |
| `ui_client.py` | Calls the API from the page |
| `tests/` | Automated tests |
| `evidence/` | Test summaries |
| `models/`, `helper_lib/` | Existing course models and code |

Menu data keeps its original languages. The interface and documentation use English.

## Menu API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Check server status |
| GET | `/menus` | List sample menus |
| GET | `/menus/{menu_id}` | Load a sample menu |
| POST | `/recognize` | Read a menu image |
| POST | `/assist` | Translate and recommend |

`/health` checks whether settings are present. It does not test the key or model access. The original course endpoints are listed in `README_ASSIGNMENTS.md`.

## Tests

```bash
.venv/bin/python -m unittest discover -v
```

All 30 tests passed. Menu tests use sample model replies. Course tests use the saved model files. Live menu tests also covered normal translation, budget filtering, allergen handling, and image upload. See `evidence/` for details.

## Limits and Remaining Work

Small or blurry text can produce wrong names, prices, or serving sizes. Dish explanations describe common recipes, not confirmed restaurant ingredients. Always check allergy information with the restaurant.

The group still needs to confirm dataset sources and licenses, check the course's training or fine-tuning requirement, and prepare the final repository, report, and presentation.

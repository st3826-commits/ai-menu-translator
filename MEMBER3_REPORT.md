# Backend and Frontend

## Overview

The app lets users upload a menu image or choose a sample menu, select a language, and request dish suggestions. FastAPI handles requests, and Streamlit provides the page. The menu features were added to the existing course server, so the earlier course endpoints remain available.

## How It Works

The page sends an uploaded image to `/recognize`. The recognition function returns dish names, descriptions, prices, and currencies. The page then sends this menu and the user's preferences to `/assist` for translation and recommendations.

The original menu fields are kept alongside the translations. Each dish has an ID that links it to any recommendation. A missing description stays empty. Prices are kept in the original currency.

The backend checks requests and uploaded files. It rejects invalid images and removes temporary files after processing. The page shows clear messages for failed requests, no matching dishes, and unverified allergens. Results can be downloaded as JSON.

Budgets apply to individual dishes. Dishes with unknown prices or a different currency cannot pass the budget check. When an allergen is entered, the app still translates the menu but skips recommendations because the ingredients cannot be verified.

One issue found during live testing was a Gemini client being closed before its request was sent. The client is now kept open until the request finishes, then closed.

## Testing

The full local test run passed 30 tests. These checked the menu API, page flow, translation code, client handling, and earlier course endpoints. Menu tests used sample model replies. The course tests used actual saved models. Image-generation tests checked that the endpoints returned PNG files; they did not measure image quality.

Live tests produced these results:

| Test | Result |
|---|---|
| Menu 10, normal translation | 30 translated entries and 3 recommendations |
| Menu 10, GBP 3.30 budget | Recommendations at GBP 2.90, 3.30, and 3.25 |
| Menu 10, peanut restriction | 30 translated entries and no recommendations |
| Chinese menu image to English | 87 extracted entries and 3 recommendations |
| No-match page | Message displayed; translations remained available |

The integrated API also returned HTTP 200 for a live Gemini request with 30 translated entries and 3 recommendations. The uploaded image test showed that the full flow worked, but some names and serving units still needed correction.

## Docker and Next Steps

Docker and Compose files are included. The API and page run as separate services using the same image. The key is supplied at startup and is not included in the package.

Docker deployment passed verification. The image built successfully and both the FastAPI and Streamlit containers became healthy. All 30 automated tests passed inside the API container. A live image upload returned four dishes with the correct names, prices and USD currency. The assistance endpoint returned Spanish translations and recommendations. A separate budget test kept all recommendations within GBP 3.30. Both live endpoints returned HTTP 200.

These checks ran on Docker Desktop using Linux ARM64 containers on macOS Apple Silicon. The package includes commands and evidence so another machine can repeat the checks. The instructor's machine has not been directly tested.

Further work includes improving recognition on small text, checking dish explanations, confirming dataset sources and course requirements. No model was trained or fine-tuned as part of this work.

import io
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.menu.api import MAX_UPLOAD_BYTES, get_assistant, get_recognizer
from app.menu.translation import assist_menu
from app.menu.schemas import Menu


def fake_generate(prompt):
    data = json.loads(prompt.split("\n", 2)[2])
    if "preferences" in data:
        return {"recommendations": [{"dish_id": data["dishes"][0]["dish_id"], "reason": "Test ranking"}]}
    return {"dishes": [{"dish_id": row["dish_id"], "translated_name": "Sample translated name",
                        "translated_description": "Sample translated description" if row.get("description") else None,
                        "general_explanation": "Test context"} for row in data["dishes"]]}


class APITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.menu = self.client.get("/menus/10").json()
        self.request = {"menu": self.menu, "target_language": "English", "preferences": {}}
        app.dependency_overrides[get_assistant] = lambda: (
            lambda menu, language, prefs: assist_menu(menu, language, prefs, generate=fake_generate)
        )

    def tearDown(self):
        app.dependency_overrides.clear()
        self.client.close()

    def test_health_and_all_sample_contracts(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.client.get("/health").json(), {
                "status": "ok", "recognition_configured": False, "translation_configured": False})
        summaries = self.client.get("/menus").json()
        self.assertEqual(len(summaries), 22)
        self.assertEqual(sum(m["dish_count"] for m in summaries), 448)
        for summary in summaries:
            response = self.client.get(f"/menus/{summary['menu_id']}")
            self.assertEqual(response.status_code, 200)
            Menu.model_validate(response.json())
        self.assertEqual(self.client.get("/menus/does-not-exist").status_code, 404)

    def test_assist_preserves_source_and_links_recommendations(self):
        response = self.client.post("/assist", json=self.request)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["recommendations"][0]["dish_id"], result["dishes"][0]["dish_id"])
        for original, translated in zip(self.menu["dishes"], result["dishes"]):
            for key in original:
                self.assertEqual(original[key], translated[key])
        self.assertIsNone(result["dishes"][0]["translated_description"])

    def test_budget_is_per_dish_and_currency_must_match(self):
        self.request["preferences"] = {"budget": "2.9", "currency": "GBP"}
        response = self.client.post("/assist", json=self.request)
        self.assertEqual(response.status_code, 200)
        for item in response.json()["recommendations"]:
            self.assertLessEqual(float(item["price"]), 2.9)
            self.assertEqual(item["currency"], "GBP")
        self.request["preferences"]["currency"] = "USD"
        self.assertEqual(self.client.post("/assist", json=self.request).json()["status"], "no_match")

    def test_allergens_withhold_recommendations_but_translate(self):
        self.request["preferences"] = {"allergens": ["peanut"]}
        response = self.client.post("/assist", json=self.request)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "allergens_unverified")
        self.assertEqual(response.json()["recommendations"], [])
        self.assertEqual(len(response.json()["dishes"]), 30)

    def test_invalid_preferences_rejected_before_provider(self):
        for prefs in [{"budget": -1, "currency": "GBP"}, {"budget": "NaN", "currency": "GBP"},
                      {"budget": 2}, {"unknown_setting": True}, {"likes": [""]}]:
            self.request["preferences"] = prefs
            self.assertEqual(self.client.post("/assist", json=self.request).status_code, 422)
        self.request["preferences"] = {}
        self.request["target_language"] = "   "
        self.assertEqual(self.client.post("/assist", json=self.request).status_code, 422)

    def test_missing_configuration_returns_503(self):
        app.dependency_overrides.clear()
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.client.post("/assist", json=self.request).status_code, 503)

    def test_provider_failure_is_sanitized(self):
        def fail(*args):
            raise RuntimeError("secret-provider-detail")
        app.dependency_overrides[get_assistant] = lambda: fail
        response = self.client.post("/assist", json=self.request)
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("secret-provider-detail", response.text)

    def test_malformed_model_output_returns_502(self):
        app.dependency_overrides[get_assistant] = lambda: lambda *args: {"dishes": []}
        self.assertEqual(self.client.post("/assist", json=self.request).status_code, 502)

    @staticmethod
    def png():
        image = io.BytesIO()
        Image.new("RGB", (8, 8), "white").save(image, format="PNG")
        return image.getvalue()

    def test_upload_uses_local_path_then_cleans_up(self):
        seen = []
        def recognize(path):
            self.assertTrue(Path(path).exists())
            seen.append(Path(path))
            return self.menu
        app.dependency_overrides[get_recognizer] = lambda: recognize
        response = self.client.post("/recognize", files={"file": ("../../unsafe.png", self.png(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), self.menu)
        self.assertFalse(seen[0].exists())
        self.assertEqual(seen[0].name, "menu.png")

    def test_upload_invalid_empty_and_too_large(self):
        for data, status in [(b"", 400), (b"not an image", 415), (b"x" * (MAX_UPLOAD_BYTES + 1), 413)]:
            response = self.client.post("/recognize", files={"file": ("menu.png", data, "image/png")})
            self.assertEqual(response.status_code, status)
        self.assertEqual(self.client.post("/recognize").status_code, 422)

    def test_upload_pixel_limit_and_unsupported_format(self):
        with patch("app.menu.api.MAX_IMAGE_PIXELS", 10):
            response = self.client.post("/recognize", files={"file": ("menu.png", self.png(), "image/png")})
            self.assertEqual(response.status_code, 413)
        image = io.BytesIO()
        Image.new("RGB", (4, 4)).save(image, format="GIF")
        response = self.client.post("/recognize", files={"file": ("menu.png", image.getvalue(), "image/png")})
        self.assertEqual(response.status_code, 415)

    def test_upload_empty_or_bad_model_results(self):
        for result, status in [({"dishes": []}, 422), ({"wrong": "schema"}, 502)]:
            app.dependency_overrides[get_recognizer] = lambda result=result: lambda path: result
            response = self.client.post("/recognize", files={"file": ("menu.png", self.png(), "image/png")})
            self.assertEqual(response.status_code, status)


if __name__ == "__main__":
    unittest.main()

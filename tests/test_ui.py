import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.main import app
from app.menu.api import get_assistant, get_recognizer
from app.menu.translation import assist_menu
from tests import test_api as fixtures
from tests.test_api import fake_generate
from ui_client import APIError


class UITests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        app.dependency_overrides[get_assistant] = lambda: (
            lambda menu, language, prefs: assist_menu(menu, language, prefs, generate=fake_generate))
        self.calls = []
        def request(method, path, **kwargs):
            self.calls.append((method, path))
            response = self.client.request(method, path, **kwargs)
            if not response.is_success:
                raise APIError(str(response.json()))
            return response.json()
        self.mock = patch("ui_client.api_request", side_effect=request)
        self.mock.start()
        self.ui = AppTest.from_file(str(Path(__file__).parents[1] / "streamlit_app.py"), default_timeout=20)

    def tearDown(self):
        self.mock.stop()
        app.dependency_overrides.clear()
        self.client.close()

    def load_sample(self):
        self.ui.run()
        self.assertFalse(self.ui.exception)
        self.ui.selectbox[0].select("10").run()
        self.ui.button[0].click().run()
        self.assertFalse(self.ui.exception)

    def test_sample_to_result_through_fastapi(self):
        self.load_sample()
        self.ui.button[-1].click().run()
        self.assertFalse(self.ui.exception)
        self.assertIn(("POST", "/assist"), self.calls)
        self.assertEqual(self.ui.session_state["result"]["status"], "ok")
        self.assertEqual(len(self.ui.session_state["result"]["dishes"]), 30)
        self.assertTrue(self.ui.warning)

    def test_invalid_budget_does_not_call_assist(self):
        self.load_sample()
        self.ui.checkbox[0].check()
        self.ui.button[-1].click().run()
        self.assertFalse(self.ui.exception)
        self.assertTrue(self.ui.error)
        self.assertNotIn(("POST", "/assist"), self.calls)

    def test_allergen_status_is_visible(self):
        self.load_sample()
        self.ui.text_input[0].input("peanut")
        self.ui.button[-1].click().run()
        self.assertFalse(self.ui.exception)
        self.assertEqual(self.ui.session_state["result"]["status"], "allergens_unverified")
        self.assertTrue(any("allergen restrictions" in i.value for i in self.ui.info))

    def test_unavailable_backend_shows_message(self):
        with patch("ui_client.api_request", side_effect=APIError("Cannot reach the API")):
            self.ui.run()
        self.assertFalse(self.ui.exception)
        self.assertTrue(any("Cannot reach the API" in e.value for e in self.ui.error))

    def test_uploaded_image_to_result_through_fastapi(self):
        menu = self.client.get("/menus/10").json()
        app.dependency_overrides[get_recognizer] = lambda: lambda path: menu
        self.ui.run()
        self.ui.radio[0].set_value("Upload image").run()
        self.ui.file_uploader[0].set_value(("menu.png", fixtures.APITests.png(), "image/png")).run()
        self.ui.button[0].click().run()
        self.assertFalse(self.ui.exception)
        self.assertIn(("POST", "/recognize"), self.calls)
        self.ui.button[-1].click().run()
        self.assertFalse(self.ui.exception)
        self.assertEqual(self.ui.session_state["result"]["status"], "ok")


if __name__ == "__main__":
    unittest.main()

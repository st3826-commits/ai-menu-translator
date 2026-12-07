import unittest
from unittest.mock import MagicMock, patch

from app.menu.translation import gemini_json


class ProviderLifecycleTests(unittest.TestCase):
    def test_request_uses_live_context_client(self):
        manager = MagicMock()
        client = manager.__enter__.return_value
        client.models.generate_content.return_value.text = '{"dishes": []}'
        with patch("dotenv.load_dotenv"), patch.dict("os.environ", {
            "GEMINI_API_KEY": "test-key", "MENU_ASSISTANT_MODEL": "test-model"
        }), patch("google.genai.Client", return_value=manager):
            self.assertEqual(gemini_json("test prompt"), {"dishes": []})
        manager.__enter__.assert_called_once()
        client.models.generate_content.assert_called_once_with(
            model="test-model", contents="test prompt",
            config={"response_mime_type": "application/json"},
        )
        manager.__exit__.assert_called_once()

    def test_provider_failure_still_closes_client(self):
        manager = MagicMock()
        manager.__exit__.return_value = False
        manager.__enter__.return_value.models.generate_content.side_effect = RuntimeError("provider failed")
        with patch("dotenv.load_dotenv"), patch.dict("os.environ", {
            "GEMINI_API_KEY": "test-key", "MENU_ASSISTANT_MODEL": "test-model"
        }), patch("google.genai.Client", return_value=manager):
            with self.assertRaisesRegex(RuntimeError, "provider failed"):
                gemini_json("test prompt")
        manager.__exit__.assert_called_once()

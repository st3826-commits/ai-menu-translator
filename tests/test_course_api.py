"""Tests for course endpoints and saved models."""
import io
import unittest

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


class CourseIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_old_and_new_routes_share_one_application(self):
        document = self.client.get("/openapi.json").json()
        paths = document["paths"]
        expected = {"/", "/generate", "/embedding", "/classify", "/generate_with_rnn",
                    "/generate_with_gan", "/generate_with_diffusion", "/generate_with_ebm",
                    "/health", "/menus", "/menus/{menu_id}", "/recognize", "/assist"}
        self.assertTrue(expected.issubset(paths))
        self.assertEqual(self.client.get("/").json(), {"Hello": "World"})

    def test_bigram_and_real_spacy_embeddings(self):
        response = self.client.post("/generate", json={"start_word": "the", "length": 5})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["generated_text"])
        response = self.client.get("/embedding", params={"word": "love"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["dimension"], 300)
        self.assertEqual(len(response.json()["embedding"]), 300)
        self.assertEqual(self.client.get("/embedding", params={"word": "hello world"}).status_code, 400)

    def test_real_cnn_checkpoint(self):
        image = io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(image, format="PNG")
        response = self.client.post("/classify", files={"file": ("test.png", image.getvalue(), "image/png")})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("class", response.json())
        self.assertTrue(0 <= response.json()["confidence"] <= 1)

    def test_real_lstm_checkpoint(self):
        response = self.client.post("/generate_with_rnn", json={"start_word": "the", "length": 5})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertTrue(response.json()["generated_text"])

    def test_real_image_generation_checkpoints(self):
        for path, parameters in [
            ("/generate_with_gan", {"num_samples": 1, "seed": 42}),
            ("/generate_with_diffusion", {"num_samples": 1, "seed": 42, "diffusion_steps": 1}),
            ("/generate_with_ebm", {"num_samples": 1, "seed": 42, "sampling_steps": 1}),
        ]:
            with self.subTest(path=path):
                response = self.client.get(path, params=parameters)
                self.assertEqual(response.status_code, 200, response.text[:200] if response.status_code != 200 else "")
                self.assertEqual(response.headers["content-type"], "image/png")
                self.assertTrue(response.content.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_course_input_validation_is_preserved(self):
        self.assertEqual(self.client.get("/generate_with_gan", params={"num_samples": 0}).status_code, 422)
        self.assertEqual(self.client.get("/generate_with_diffusion", params={"diffusion_steps": 0}).status_code, 422)
        response = self.client.post("/generate_with_rnn", json={"start_word": "the", "length": 0})
        self.assertEqual(response.status_code, 400)

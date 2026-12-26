"""Endpoint smoke tests for the demo frontend."""

from __future__ import annotations

import unittest
import warnings

warnings.filterwarnings(
    "ignore", message="Using `httpx` with `starlette.testclient` is deprecated"
)

from fastapi.testclient import TestClient

from demo.app import app
from demo.inference import sample_tile_bytes


class DemoApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)

    def test_index_and_static_assets(self) -> None:
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("text/html", page.headers["content-type"])
        self.assertIn("木材表面缺陷", page.text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        self.assertEqual(self.client.get("/static/styles.css").status_code, 200)

    def test_info_and_sample_endpoints(self) -> None:
        info = self.client.get("/api/info")
        self.assertEqual(info.status_code, 200)
        payload = info.json()
        self.assertEqual(len(payload["models"]), 2)
        self.assertEqual(len(payload["samples"]), 8)

        tile = self.client.get("/api/samples/0-04")
        self.assertEqual(tile.status_code, 200)
        self.assertEqual(tile.headers["content-type"], "image/jpeg")
        self.assertTrue(tile.content.startswith(b"\xff\xd8"))
        self.assertEqual(self.client.get("/api/samples/not-a-sample").status_code, 404)

    def test_predict_accepts_image_and_rejects_bad_upload(self) -> None:
        response = self.client.post(
            "/api/predict",
            files={"file": ("0-04.jpg", sample_tile_bytes("0-04"), "image/jpeg")},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["filename"], "0-04.jpg")
        self.assertEqual(len(payload["predictions"]), 2)
        self.assertTrue(payload["processed_preview"].startswith("data:image/jpeg;base64,"))
        for prediction in payload["predictions"]:
            self.assertEqual(len(prediction["probabilities"]), 8)

        bad = self.client.post(
            "/api/predict",
            files={"file": ("not-an-image.txt", b"plain text", "text/plain")},
        )
        self.assertEqual(bad.status_code, 400)
        self.assertIn("无法解析图片", bad.json()["detail"])


if __name__ == "__main__":
    unittest.main()

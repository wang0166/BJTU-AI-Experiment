"""Serve the classroom prediction demo on this computer."""

from __future__ import annotations

import argparse
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image, UnidentifiedImageError

from predict_image import available_models, load_predictor, predict_image


MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 24_000_000
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "BMP")
PAGE = Path(__file__).with_name("demo_web.html")


class DemoHandler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(20)
        super().setup()

    def send_content(self, status, content_type, content):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, data):
        content = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_content(status, "application/json; charset=utf-8", content)

    def do_GET(self):
        if self.path == "/":
            option = '<option value="enhanced">DINOv2</option>' if "enhanced" in self.server.models else ""
            page = PAGE.read_text("utf-8").replace("<!-- enhanced-option -->", option)
            self.send_content(200, "text/html; charset=utf-8", page.encode("utf-8"))
        else:
            self.send_error(404)

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path != "/predict":
            self.send_error(404)
            return

        port = self.server.server_port
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        host = self.headers.get("Host")
        if host not in hosts or self.headers.get("Origin") not in (None, f"http://{host}"):
            self.send_json(403, {"error": "请在本机的演示页面上传图片。"})
            return

        model = parse_qs(request.query).get("model", [""])[0]
        if model not in self.server.models:
            self.send_json(400, {"error": "请选择一个分类模型。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if size <= 0 or size > MAX_BYTES:
            self.send_json(413, {"error": "请选择一张 15 MB 以内的图片。"})
            return

        try:
            with Image.open(BytesIO(self.rfile.read(size)), formats=IMAGE_FORMATS) as image:
                if image.width * image.height > MAX_PIXELS:
                    self.send_json(413, {"error": "请将图片缩小至 2,400 万像素以内再试。"})
                    return
                image.load()
                predictions = predict_image(image, model)
        except Image.DecompressionBombError:
            self.send_json(413, {"error": "图片尺寸过大，请缩小后再试。"})
            return
        except (UnidentifiedImageError, OSError):
            self.send_json(400, {"error": "无法读取图片，请选择有效的 JPG、PNG、WebP 或 BMP。"})
            return
        except (ValueError, RuntimeError, ImportError) as error:
            self.log_error("Prediction failed: %s", error)
            self.send_json(500, {"error": "识别失败，请查看启动窗口中的错误信息。"})
            return

        threshold = load_predictor(model, "cpu").review_margin if model == "enhanced" else 0.15
        margin = predictions[0]["confidence"] - predictions[1]["confidence"]
        self.send_json(200, {"model": model, "predictions": predictions, "review": margin < threshold})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Open the local page after loading the models")
    args = parser.parse_args()

    with HTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
        server.models = available_models()
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"请在浏览器打开 {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()

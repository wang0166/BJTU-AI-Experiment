"""FastAPI backend for the local wood-defect demo frontend."""

from __future__ import annotations

import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

try:  # ``python -m demo.app``
    from .inference import Predictor, sample_tile_bytes
except ImportError:  # ``python demo/app.py``
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from demo.inference import Predictor, sample_tile_bytes

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 30_000_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load both frozen models once, before the server starts accepting requests.
    app.state.predictor = Predictor()
    yield


app = FastAPI(
    title="木材表面缺陷分类演示",
    description="VGG11-BN / ResNet18 最终冻结权重的本地推理演示。",
    docs_url="/api/docs",
    redoc_url=None,
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html; charset=utf-8")


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/info")
def info() -> dict:
    return app.state.predictor.info()


@app.get("/api/samples/{sample_id}")
def sample(sample_id: str) -> Response:
    try:
        data = sample_tile_bytes(sample_id)
    except (KeyError, FileNotFoundError):
        raise HTTPException(status_code=404, detail="示例图片不存在") from None
    except ValueError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="上传的文件为空")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="图片不能超过 10 MB")
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            if opened.width * opened.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="图片分辨率过大")
            opened.load()
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except HTTPException:
        raise
    except Exception as error:  # PIL raises several unrelated exception types
        raise HTTPException(
            status_code=400, detail="无法解析图片，请上传 JPG、PNG 或 WebP 图片"
        ) from error
    result = app.state.predictor.predict(image)
    result["filename"] = file.filename or "upload"
    return result


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("DEMO_HOST", "127.0.0.1")
    port = int(os.environ.get("DEMO_PORT", "7860"))
    uvicorn.run(app, host=host, port=port)

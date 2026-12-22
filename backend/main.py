"""FastAPI service for CNN and VGG16 image predictions."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models import build_model  # noqa: E402


CHECKPOINT_DIR = PROJECT_ROOT / "saved_models"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_CACHE: dict[str, tuple[torch.nn.Module, list[str], transforms.Compose]] = {}
CACHE_LOCK = Lock()

app = FastAPI(
    title="Image Classification API",
    description="Predict scene categories with a trained CNN or VGG16 model.",
    version="1.0.0",
)


def read_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location=DEVICE, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def get_model(model_name: str):
    if model_name in MODEL_CACHE:
        return MODEL_CACHE[model_name]
    checkpoint_path = CHECKPOINT_DIR / f"{model_name}.pth"
    if not checkpoint_path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"The {model_name.upper()} checkpoint is not available. Train that model first.",
        )
    with CACHE_LOCK:
        if model_name in MODEL_CACHE:
            return MODEL_CACHE[model_name]
        try:
            checkpoint = read_checkpoint(checkpoint_path)
            class_to_idx = checkpoint["class_to_idx"]
            classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda pair: pair[1])]
            model = build_model(model_name, num_classes=len(classes), pretrained=False).to(DEVICE)
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            size = 224 if model_name == "vgg16" else 128
            if model_name == "vgg16":
                mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            else:
                mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
            preprocess = transforms.Compose(
                [transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(mean, std)]
            )
            MODEL_CACHE[model_name] = (model, classes, preprocess)
            return MODEL_CACHE[model_name]
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Could not load the {model_name.upper()} checkpoint: {exc}") from exc


@app.get("/")
def root() -> dict:
    return {"message": "Image Classification API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "device": str(DEVICE),
        "models": {
            name: {"checkpoint_available": (CHECKPOINT_DIR / f"{name}.pth").is_file(), "loaded": name in MODEL_CACHE}
            for name in ("cnn", "vgg16")
        },
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...), model: str = Form(...)) -> dict:
    model_name = model.strip().lower()
    if model_name not in {"cnn", "vgg16"}:
        raise HTTPException(status_code=422, detail="model must be either 'cnn' or 'vgg16'")
    raw = await image.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image uploads must be 10 MB or smaller")
    try:
        with Image.open(io.BytesIO(raw)) as opened_image:
            if opened_image.width * opened_image.height > 50_000_000:
                raise HTTPException(status_code=400, detail="Image dimensions are too large")
            rgb_image = opened_image.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="Upload a valid JPEG, PNG, BMP, or WebP image") from exc

    classifier, classes, preprocess = get_model(model_name)
    tensor = preprocess(rgb_image).unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        probabilities = torch.softmax(classifier(tensor), dim=1)[0]
    count = min(3, len(classes))
    values, indices = torch.topk(probabilities, k=count)
    top_predictions = [
        {"class": classes[index], "confidence": round(float(value), 6)}
        for value, index in zip(values.cpu().tolist(), indices.cpu().tolist())
    ]
    best = top_predictions[0]
    return {
        "model": model_name,
        "predicted_class": best["class"],
        "confidence": best["confidence"],
        "confidence_percent": round(best["confidence"] * 100, 2),
        "top_predictions": top_predictions,
    }

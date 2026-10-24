"""Image validation and MobileNetV3-Small inference for CropGuard."""

from functools import lru_cache
from io import BytesIO
import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "results" / "mobilenetv3" / "best_model.pth"
METADATA_PATH = PROJECT_ROOT / "results" / "mobilenetv3" / "artifacts" / "model_metadata.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFIDENCE_THRESHOLD = 0.70
IMAGE_SIZE = 224
SUPPORTED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}

eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _metadata_class_names():
    try:
        with METADATA_PATH.open("r", encoding="utf-8") as stream:
            return json.load(stream)["class_names"]
    except (OSError, ValueError, KeyError, TypeError):
        return []


# Keep class names available to callers without loading the model at import time.
class_names = _metadata_class_names()
model = None


@lru_cache(maxsize=1)
def load_model():
    """Load and cache the trained checkpoint on the selected device."""
    global model, class_names
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    names = checkpoint.get("class_names") or class_names
    if not names:
        raise ValueError("Checkpoint and model metadata do not contain class names.")

    loaded_model = models.mobilenet_v3_small(weights=None)
    loaded_model.classifier[3] = torch.nn.Linear(loaded_model.classifier[3].in_features, len(names))
    loaded_model.load_state_dict(checkpoint["model_state_dict"])
    loaded_model.to(DEVICE)
    loaded_model.eval()
    model, class_names = loaded_model, list(names)
    return model, class_names


def is_model_available():
    """Return whether the expected trained checkpoint is present."""
    return CHECKPOINT_PATH.is_file()


def _error(status, message):
    return {
        "status": status,
        "error_code": status,
        "message": message,
        "predicted_class": None,
    }


def predict_leaf(image_source, threshold=CONFIDENCE_THRESHOLD):
    """Predict from a filesystem path or encoded image bytes.

    Confidence values retain the existing API's 0–100 percentage convention.
    """
    if isinstance(image_source, (str, Path)):
        image_path = Path(image_source)
        if not image_path.is_file():
            return _error("FILE_NOT_FOUND", "Image file was not found.")
        try:
            image_source = image_path.read_bytes()
        except OSError:
            return _error("INVALID_IMAGE", "The uploaded file is not a valid or readable image.")

    if not isinstance(image_source, (bytes, bytearray, memoryview)):
        return _error("INVALID_IMAGE", "The uploaded file is not a valid or readable image.")

    try:
        with Image.open(BytesIO(bytes(image_source))) as img:
            img.verify()
        with Image.open(BytesIO(bytes(image_source))) as img:
            if img.format not in SUPPORTED_IMAGE_FORMATS:
                return _error("INVALID_IMAGE", "The uploaded file type is not supported.")
            image = img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return _error("INVALID_IMAGE", "The uploaded file is not a valid or readable image.")

    try:
        loaded_model, names = load_model()
        image_tensor = eval_transform(image).unsqueeze(0).to(DEVICE)
        with torch.inference_mode():
            probabilities = F.softmax(loaded_model(image_tensor), dim=1)[0]

        top_probs, top_indices = torch.topk(probabilities, k=min(3, len(names)))
        top_predictions = [
            {"disease": names[index.item()], "confidence": round(prob.item() * 100, 2)}
            for prob, index in zip(top_probs, top_indices)
        ]
        confidence = top_probs[0].item()
        if confidence < threshold:
            return {
                "status": "Uncertain",
                "message": "Please upload a clearer image or seek expert assessment.",
                "predicted_class": None,
                "top_confidence_percent": round(confidence * 100, 2),
                "top_predictions": top_predictions,
            }
        return {
            "status": "Prediction available",
            "predicted_class": names[top_indices[0].item()],
            "top_confidence_percent": round(confidence * 100, 2),
            "top_predictions": top_predictions,
        }
    except Exception:
        logger.exception("CropGuard prediction failed")
        return _error("PREDICTION_FAILED", "The image could not be processed. Please try again.")


from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT / "results" / "mobilenetv3" / "best_model.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CONFIDENCE_THRESHOLD = 0.70
IMAGE_SIZE = 224


# --------------------------------------------------
# Image preprocessing
# Must match the training/evaluation preprocessing
# --------------------------------------------------

eval_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

def load_model():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    class_names = checkpoint["class_names"]

    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(
        model.classifier[3].in_features,
        len(class_names)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, class_names


model, class_names = load_model()


# --------------------------------------------------
# Prediction function
# --------------------------------------------------

def predict_leaf(image_path, threshold=CONFIDENCE_THRESHOLD):
    image_path = Path(image_path)

    if not image_path.is_file():
        return {
    "status": "FILE_NOT_FOUND",
    "error_code": "FILE_NOT_FOUND",
    "message": "Image file was not found.",
    "predicted_class": None
}
    try:
        with Image.open(image_path) as img:
            img.verify()

        with Image.open(image_path) as img:
            image = img.convert("RGB")

    except (UnidentifiedImageError, OSError, ValueError):
        return {
    "status": "INVALID_IMAGE",
    "error_code": "INVALID_IMAGE",
    "message": "The uploaded file is not a valid or readable image.",
    "predicted_class": None
}

    try:
        image_tensor = eval_transform(image).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            logits = model(image_tensor)
            probabilities = F.softmax(logits, dim=1)[0]

        top_probs, top_indices = torch.topk(
            probabilities,
            k=min(3, len(class_names))
        )

        top_predictions = [
            {
                "disease": class_names[index.item()],
                "confidence": round(prob.item() * 100, 2)
            }
            for prob, index in zip(top_probs, top_indices)
        ]

        confidence = top_probs[0].item()

        if confidence < threshold:
            return {
                "status": "Uncertain",
                "message": (
                    "Please upload a clearer image or seek expert assessment."
                ),
                "predicted_class": None,
                "top_confidence_percent": round(confidence * 100, 2),
                "top_predictions": top_predictions
            }

        return {
            "status": "Prediction available",
            "predicted_class": class_names[top_indices[0].item()],
            "top_confidence_percent": round(confidence * 100, 2),
            "top_predictions": top_predictions
        }

    except Exception as exc:
        print(f"Prediction error: {type(exc).__name__}: {exc}")

        return {
            "status": "Error",
            "error_code": "PREDICTION_FAILED",
            "message": "The image could not be processed. Please try again.",
            "predicted_class": None
        }

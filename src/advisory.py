
import json
from pathlib import Path

# Locate the project and advisory knowledge base
PROJECT_ROOT = Path(__file__).resolve().parents[1]
ADVISORY_PATH = PROJECT_ROOT / "data" / "advisory_kb.json"

if not ADVISORY_PATH.is_file():
    raise FileNotFoundError(
        f"Advisory knowledge base not found: {ADVISORY_PATH}"
    )

with ADVISORY_PATH.open("r", encoding="utf-8") as file:
    ADVISORY_KB = json.load(file)


def get_advisory(prediction_result):
    """Convert a model prediction into curated preliminary guidance."""

    if not isinstance(prediction_result, dict):
        return {
            "status": "Needs review",
            "message": "Prediction result is missing or invalid.",
            "advisory": None
        }

    predicted_class = prediction_result.get("predicted_class")
    confidence = prediction_result.get("top_confidence_percent", 0)

    if not predicted_class:
        return {
            "status": "Needs review",
            "message": (
                "The prediction is uncertain. Please upload a clearer "
                "image or seek expert assessment."
            ),
            "advisory": None
        }

    advisory = ADVISORY_KB.get(predicted_class)

    if advisory is None:
        return {
            "status": "Needs review",
            "message": "No curated advisory is available for this class.",
            "advisory": None
        }

    return {
        "status": "Preliminary guidance",
        "predicted_class": predicted_class,
        "confidence_percent": confidence,
        "disease_name": advisory["name"],
        "summary": advisory["summary"],
        "recommended_next_steps": advisory["actions"],
        "notice": (
            "This is an AI-generated image classification with curated "
            "general guidance, not a confirmed diagnosis. Similar symptoms "
            "can have different causes. Consult a local agricultural "
            "expert before making treatment decisions."
        )
    }


print(f"Advisory knowledge base loaded: {len(ADVISORY_KB)} classes")

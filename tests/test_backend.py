#tests
from pathlib import Path

from PIL import Image, ImageDraw

from src.model_predictor import predict_leaf, class_names
from src.advisory import ADVISORY_KB, get_advisory


def test_all_classes_have_advisories():
    assert set(class_names) == set(ADVISORY_KB.keys())


def test_valid_image_prediction(tmp_path):
    image_path = tmp_path / "sample_leaf.png"
    image = Image.new("RGB", (256, 256), color=(190, 220, 170))
    ImageDraw.Draw(image).ellipse((48, 32, 208, 224), fill=(55, 125, 50))
    image.save(image_path)
    result = predict_leaf(image_path)

    assert isinstance(result, dict)
    assert result.get("status") in {"Prediction available", "Uncertain"}
    if result["status"] == "Prediction available":
        assert result.get("predicted_class") in class_names
    else:
        assert result.get("predicted_class") is None
    assert 0 <= result.get("top_confidence_percent", -1) <= 100
    assert 1 <= len(result.get("top_predictions", [])) <= 3


def test_missing_file(tmp_path):
    result = predict_leaf(tmp_path / "this_file_does_not_exist.jpg")

    assert result.get("status") == "FILE_NOT_FOUND"


def test_invalid_image():
    import tempfile

    with tempfile.NamedTemporaryFile(
        suffix=".jpg", delete=False
    ) as temp:
        temp.write(b"this is not a valid image")
        temp_path = temp.name

    try:
        result = predict_leaf(temp_path)
        assert result.get("status") == "INVALID_IMAGE"
    finally:
        Path(temp_path).unlink(missing_ok=True)


def test_uncertain_advisory():
    result = get_advisory({
        "status": "Uncertain",
        "predicted_class": None
    })

    assert result["status"] == "Needs review"
    assert result["advisory"] is None

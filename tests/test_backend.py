
from pathlib import Path

from src.model_predictor import predict_leaf, class_names
from src.advisory import ADVISORY_KB, get_advisory


def test_all_classes_have_advisories():
    assert set(class_names) == set(ADVISORY_KB.keys())


def test_valid_image_prediction():
    test_csv = Path(
        r"D:\CropGuard\data\manifests_color_only\test.csv"
    )

    import pandas as pd

    test_df = pd.read_csv(test_csv)
    image_path = test_df.iloc[0]["path"]

    result = predict_leaf(image_path)

    assert isinstance(result, dict)
    assert result.get("predicted_class") in class_names
    assert 0 <= result.get("top_confidence_percent", -1) <= 100


def test_missing_file():
    result = predict_leaf(
        r"D:\CropGuard\this_file_does_not_exist.jpg"
    )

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

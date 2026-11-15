"""Example glue code for the existing CropGuard prediction pipeline.

Use this pattern inside your existing POST /predict route after the upload has
been saved and predict_leaf(image_path) has returned its dictionary.
"""
from src.advisory import get_advisory
from src.llm_advisor import CropGuardLLM

llm = CropGuardLLM()

def build_prediction_response(image_path: str) -> dict:
    from src.model_predictor import predict_leaf

    prediction_result = predict_leaf(image_path)  # preserve exact CNN result
    curated_advisory = get_advisory(prediction_result)

    response = {
        "prediction": prediction_result,
        "advisory": curated_advisory,
    }

    # Generate an LLM advisory only for valid/uncertain model outputs.
    # If no API key is configured, keep CNN + curated advisory working.
    try:
        response["llm_advisory"] = llm.generate_advisory(prediction_result)
    except Exception as exc:
        response["llm_advisory"] = None
        response["llm_status"] = "unavailable"
        # Log exception server-side; do not expose provider internals to clients.
        print(f"CropGuard LLM unavailable: {type(exc).__name__}")

    return response

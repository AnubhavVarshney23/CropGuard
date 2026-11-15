# CropGuard LLM — tailored to your uploaded notebook

I inspected the uploaded `cropgaurd.ipynb`. Your final structured `predict_leaf()`
returns these fields:

- `status`
- `predicted_class`
- `top_confidence_percent`
- `top_predictions` (each item has `disease` and `confidence`)

The notebook's `get_advisory()` reads `predicted_class` and
`top_confidence_percent` and returns curated guidance. The code here uses that
exact prediction result shape; you do not need to rename it to `class_name`,
`confidence`, or `top_k`.

## Add the files

Copy the `src/` files into your existing `src/` directory and
`data/advisory_kb.json` into your existing `data/` directory. Do not overwrite
your existing `src/advisory.py`, `src/model_predictor.py`, or `src/main.py`.

## Install and configure

```powershell
pip install -r requirements-llm.txt
Copy-Item .env.example .env
```

Edit `.env` and insert your API key. Ensure `.env` is in `.gitignore`.
At the top of `src/main.py`, load it:

```python
from dotenv import load_dotenv
load_dotenv()
```

## Register the optional routes

In `src/main.py`, after `app = FastAPI(...)`:

```python
from src.llm_routes import router as llm_router
app.include_router(llm_router)
```

Keep your existing `/predict`, `/health`, and root routes unchanged.

## API usage

POST `/llm/advisory` with the exact result dictionary from `predict_leaf()`:

```json
{
  "prediction_result": {
    "status": "Prediction available",
    "predicted_class": "Tomato___Early_blight",
    "top_confidence_percent": 98.71,
    "top_predictions": [
      {"disease": "Tomato___Early_blight", "confidence": 98.71},
      {"disease": "Tomato___Target_Spot", "confidence": 0.80},
      {"disease": "Tomato___Late_blight", "confidence": 0.30}
    ]
  },
  "language": "English"
}
```

POST `/chat`:

```json
{
  "message": "How can I prevent this from spreading?",
  "prediction_result": {
    "status": "Prediction available",
    "predicted_class": "Tomato___Early_blight",
    "top_confidence_percent": 98.71,
    "top_predictions": []
  },
  "language": "Hindi",
  "history": []
}
```

## Connect directly to your image-prediction route

Use `src/llm_integration_example.py` as a pattern. The essential call is:

```python
prediction_result = predict_leaf(saved_image_path)
llm_text = llm.generate_advisory(prediction_result)
```

You can return `prediction_result`, your existing `get_advisory(prediction_result)`,
and `llm_text` together in your `/predict` JSON response. Do not call the LLM
when image validation/prediction returned an error. The helper handles uncertain
predictions by telling the LLM not to assert a disease.

## Important

The notebook is a training/inference notebook, not the complete FastAPI source.
It contains no FastAPI route implementation. The exact current `src/main.py`
was not included in the uploaded file, so router registration and the final
placement of the helper call must be made in your actual `main.py`.

The LLM is an explanatory layer, not a second disease detector. It must not
change the CNN's predicted class. Advice is general information, not a confirmed
agricultural diagnosis. Avoid exact pesticide doses and follow local registered
product labels and expert advice.

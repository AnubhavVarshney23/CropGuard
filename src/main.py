"""FastAPI application exposing CropGuard image predictions."""

from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src import model_predictor
from src.advisory import get_advisory

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

app = FastAPI(title="CropGuard API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(StarletteHTTPException)
async def http_error_handler(request: Request, exc: StarletteHTTPException):
    detail = exc.detail
    if isinstance(detail, dict) and "error" in detail:
        payload = detail
    else:
        payload = {
            "status": "error",
            "error": {"code": "HTTP_ERROR", "message": str(detail)},
        }
    return JSONResponse(status_code=exc.status_code, content=payload, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "status": "error",
            "error": {"code": "INVALID_REQUEST", "message": "The request body is invalid."},
        },
    )


@app.get("/")
def root():
    return {"status": "success", "message": "CropGuard API is running."}


@app.get("/health")
def health():
    available = model_predictor.is_model_available()
    return {
        "status": "ok" if available else "degraded",
        "model": {
            "checkpoint_available": available,
            "loaded": model_predictor.model is not None,
        },
    }


@app.post("/predict")
async def predict(file: Optional[UploadFile] = File(default=None)):
    if file is None:
        raise HTTPException(
            status_code=400,
            detail={"status": "error", "error": {"code": "FILE_NOT_FOUND", "message": "An image file is required."}},
        )

    if file.content_type and not file.content_type.lower().startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail={"status": "error", "error": {"code": "UNSUPPORTED_MEDIA_TYPE", "message": "Upload a supported image file."}},
        )

    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail={"status": "error", "error": {"code": "FILE_TOO_LARGE", "message": "Image uploads must be 10 MB or smaller."}},
        )
    if not contents:
        raise HTTPException(
            status_code=400,
            detail={"status": "error", "error": {"code": "INVALID_IMAGE", "message": "The uploaded image is empty."}},
        )

    result = model_predictor.predict_leaf(contents)
    if result.get("status") in {"INVALID_IMAGE", "FILE_NOT_FOUND"}:
        raise HTTPException(
            status_code=400,
            detail={"status": "error", "error": {"code": result["error_code"], "message": result["message"]}},
        )
    if result.get("status") == "PREDICTION_FAILED":
        raise HTTPException(
            status_code=503,
            detail={"status": "error", "error": {"code": result["error_code"], "message": result["message"]}},
        )

    top_predictions = [
        {"class": item["disease"], "confidence": item["confidence"] / 100}
        for item in result.get("top_predictions", [])
    ]
    prediction = {
        "disease": result.get("predicted_class"),
        "confidence": result.get("top_confidence_percent", 0) / 100,
        "top_3_predictions": top_predictions,
    }
    uncertain = result.get("status") == "Uncertain"
    return {
        "status": "uncertain" if uncertain else "success",
        "prediction": prediction,
        "advisory": get_advisory(result),
    }

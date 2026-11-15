from typing import Any, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .llm_advisor import CropGuardLLM, LLMNotConfigured, LLMRequestFailed

router = APIRouter(tags=["CropGuard LLM"])
llm = CropGuardLLM()


class AdvisoryRequest(BaseModel):
    # Send the complete dict returned by predict_leaf(), unchanged.
    prediction_result: dict[str, Any]
    language: str = "English"
    farmer_context: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=3000)
    prediction_result: Optional[dict[str, Any]] = None
    history: list[dict[str, str]] = Field(default_factory=list)
    language: str = "English"
    farmer_context: dict[str, Any] = Field(default_factory=dict)


def _run(fn):
    try:
        return fn()
    except LLMNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except LLMRequestFailed:
        raise HTTPException(status_code=502, detail="CropGuard LLM is temporarily unavailable.")


@router.post("/llm/advisory")
def llm_advisory(req: AdvisoryRequest):
    answer = _run(lambda: llm.generate_advisory(
        req.prediction_result, req.language, req.farmer_context))
    return {"answer": answer, "language": req.language}


@router.post("/chat")
def llm_chat(req: ChatRequest):
    answer = _run(lambda: llm.chat(
        req.message, req.prediction_result, req.history,
        req.language, req.farmer_context))
    return {"answer": answer, "language": req.language}


@router.post("/llm/follow-up")
def llm_follow_up(req: ChatRequest):
    return llm_chat(req)

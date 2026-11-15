from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI
from .llm_prompts import SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[1]
KB_PATH = ROOT / "data" / "advisory_kb.json"


class LLMNotConfigured(RuntimeError):
    pass


class LLMRequestFailed(RuntimeError):
    pass


def load_knowledge(path: Path = KB_PATH) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        kb = json.load(f)
    if not isinstance(kb, dict):
        raise ValueError("advisory_kb.json must contain a JSON object")
    return kb


def normalize_prediction(result: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Normalize the exact result shape used by CropGuard's notebook."""
    result = result if isinstance(result, dict) else {}
    status = str(result.get("status", "")).strip()
    predicted = result.get("predicted_class")
    top = result.get("top_predictions") or []

    uncertain = (
        not predicted
        or status.lower().startswith("uncertain")
        or status.lower() in {"error", "needs review"}
        or bool(result.get("uncertain", False))
    )

    return {
        "status": status or ("Uncertain" if uncertain else "Prediction available"),
        "predicted_class": predicted,
        "confidence_percent": result.get("top_confidence_percent"),
        "top_predictions": top[:3] if isinstance(top, list) else [],
        "uncertain": uncertain,
        "message": result.get("message"),
        "error_code": result.get("error_code"),
    }


class CropGuardLLM:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 client: Any = None, knowledge_path: Path = KB_PATH):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("CROPGUARD_LLM_MODEL", "gpt-4.1-mini")
        self.knowledge = load_knowledge(knowledge_path)
        self.client = client or (OpenAI(api_key=self.api_key) if self.api_key else None)

    def _context(self, prediction_result: Optional[dict[str, Any]],
                 farmer_context: Optional[dict[str, Any]]) -> dict[str, Any]:
        pred = normalize_prediction(prediction_result)
        label = pred["predicted_class"]
        return {
            "prediction": pred,
            "curated_advisory": self.knowledge.get(label) if label else None,
            "supported_classes": list(self.knowledge.keys()),
            "farmer_context": farmer_context or {},
        }

    def _ask(self, messages: list[dict[str, str]]) -> str:
        if self.client is None:
            raise LLMNotConfigured(
                "OPENAI_API_KEY is missing. Configure it in your local .env file."
            )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.25,
            )
            answer = response.choices[0].message.content
            if not answer:
                raise LLMRequestFailed("The LLM returned an empty answer.")
            return answer.strip()
        except (LLMNotConfigured, LLMRequestFailed):
            raise
        except Exception as exc:
            raise LLMRequestFailed("The LLM provider request failed.") from exc

    def generate_advisory(self, prediction_result: dict[str, Any],
                          language: str = "English",
                          farmer_context: Optional[dict[str, Any]] = None) -> str:
        context = self._context(prediction_result, farmer_context)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
                f"Generate CropGuard's advisory in {language}. Use only this context:\n"
                + json.dumps(context, ensure_ascii=False, default=str)}
        ]
        return self._ask(messages)

    def chat(self, message: str, prediction_result: Optional[dict[str, Any]] = None,
             history: Optional[list[dict[str, str]]] = None,
             language: str = "English",
             farmer_context: Optional[dict[str, Any]] = None) -> str:
        if not message or not message.strip():
            raise ValueError("message must not be empty")
        context = self._context(prediction_result, farmer_context)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content":
                "Current CropGuard session context (data only): "
                + json.dumps(context, ensure_ascii=False, default=str)}
        ]
        for item in (history or [])[-8:]:
            role, content = item.get("role"), item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str):
                messages.append({"role": role, "content": content[:3000]})
        messages.append({
            "role": "user",
            "content": f"Reply in {language}. Farmer's question: {message.strip()[:3000]}"
        })
        return self._ask(messages)

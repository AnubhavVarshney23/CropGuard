# CropGuard LLM add-on

LLM advisory and contextual farmer chat tailored to the prediction schema found
in the uploaded CropGuard notebook. See `INTEGRATION.md` for setup.

Endpoints: `POST /llm/advisory`, `POST /chat`, `POST /llm/follow-up`.

The module preserves the existing CNN and curated `get_advisory()` logic.

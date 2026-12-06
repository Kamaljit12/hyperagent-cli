"""
Provider-aware structured output adapter.

Strategy per provider:
  - OpenAI / Mistral / Gemini  → response_format={"type":"json_object"} + Pydantic parse
  - Groq                        → JSON mode + Pydantic parse + 1 reformat retry
  - Ollama                      → prompt-based JSON schema + Pydantic parse + 1 reformat retry
  - Anthropic                   → system prompt injection + Pydantic parse
"""

import json
from typing import Type, TypeVar
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# Providers that support JSON object mode natively
_JSON_MODE_PROVIDERS = {"openai", "gemini", "mistral", "groq"}


def supports_json_mode(model: str) -> bool:
    provider = model.split("/")[0].lower()
    return provider in _JSON_MODE_PROVIDERS


def build_schema_prompt(schema: Type[BaseModel]) -> str:
    """Append a JSON schema instruction to the system prompt for non-native providers."""
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    return (
        f"\n\nYou MUST respond with a single valid JSON object that conforms to this schema:\n"
        f"```json\n{schema_json}\n```\n"
        "Output only the JSON object — no markdown fences, no explanation."
    )


def parse_response(raw: str, schema: Type[T]) -> T:
    """
    Parse a raw LLM string into a Pydantic model.
    Strips markdown fences if present, then validates.
    Raises ValueError with a reformat hint on failure.
    """
    text = raw.strip()

    # Strip ```json ... ``` or ``` ... ``` fences
    if text.startswith("```"):
        lines = text.splitlines()
        # drop first and last fence lines
        inner = lines[1:] if lines[0].startswith("```") else lines
        if inner and inner[-1].strip() == "```":
            inner = inner[:-1]
        text = "\n".join(inner).strip()

    try:
        data = json.loads(text)
        return schema.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise ValueError(
            f"Could not parse response as {schema.__name__}: {exc}\nRaw:\n{raw[:500]}"
        ) from exc


def reformat_prompt(raw: str, schema: Type[BaseModel], error: str) -> list[dict]:
    """Return a correction prompt when first parse fails."""
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    return [
        {
            "role": "user",
            "content": (
                f"Your previous response failed JSON validation:\n{error}\n\n"
                f"Schema:\n```json\n{schema_json}\n```\n\n"
                f"Previous output:\n{raw}\n\n"
                "Return ONLY a corrected JSON object with no markdown or explanation."
            ),
        }
    ]

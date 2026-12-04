"""One safe way to call the LLM and get back validated, structured data.

- The API key comes ONLY from the environment / .env file, never from code.
- JSON mode + a Pydantic schema: the reply must match the expected shape.
- One automatic retry if the reply is malformed; every call reports tokens, cost and time.
"""
import json
import os
import time
from dataclasses import dataclass, field

from pydantic import BaseModel, ValidationError

from study.config import LLM_BASE_URL, LLM_MODEL, PRICES

_client = None


def get_client():
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY", "")
        if not key or key.startswith("gsk_your"):
            raise RuntimeError("GROQ_API_KEY is not set. Put it in your .env file (see .env.example).")
        from openai import OpenAI
        _client = OpenAI(api_key=key, base_url=LLM_BASE_URL)
    return _client


@dataclass
class CallStats:
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    attempts: int = 0
    malformed: int = 0
    errors: list = field(default_factory=list)


def cost_of(model, prompt_tokens, completion_tokens):
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1e6


def call_json(system: str, user: str, schema: type[BaseModel], *, temperature=0.2,
              model=LLM_MODEL, client=None, max_tokens=2048, retries=1):
    """Return (validated_object_or_None, CallStats)."""
    client = client or get_client()
    stats = CallStats()
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    start = time.perf_counter()
    for _ in range(retries + 1):
        stats.attempts += 1
        resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature,
                                              max_tokens=max_tokens, response_format={"type": "json_object"})
        stats.input_tokens += resp.usage.prompt_tokens
        stats.output_tokens += resp.usage.completion_tokens
        stats.cost_usd += cost_of(model, resp.usage.prompt_tokens, resp.usage.completion_tokens)
        text = resp.choices[0].message.content or ""
        try:
            obj = schema.model_validate(json.loads(text))
            stats.latency_ms = (time.perf_counter() - start) * 1000
            return obj, stats
        except (json.JSONDecodeError, ValidationError) as e:
            stats.malformed += 1
            stats.errors.append(str(e)[:200])
            # tell the model exactly what was wrong, then try once more
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": f"That JSON was invalid: {str(e)[:300]}. Reply again with valid JSON only."}]
    stats.latency_ms = (time.perf_counter() - start) * 1000
    return None, stats

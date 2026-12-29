"""TypeSafe's /v1/systemone shape is shared by OpenRouter and llama-server; Gemini's
/v1beta/decisions is translated to it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

import httpx

from gateway.core.config import DECISION_PROVIDERS, DECISION_PROVIDERS_SELF_HOSTED
from gateway.core.metered_pricing import quantize_cost
from gateway.services.provider_kwargs import split_selector

if TYPE_CHECKING:
    from gateway.core.config import GatewayConfig
    from gateway.schemas.inference import DecisionRequest, DecisionResponse

_ENDPOINTS: dict[str, tuple[str | None, str]] = {
    "typesafe": ("https://api.typesafe.ai", "/v1/systemone"),
    "openrouter": ("https://openrouter.ai/api", "/alpha/decisions"),
    "gemini": ("https://generativelanguage.googleapis.com", "/v1beta/decisions"),
    "llamacpp": (None, "/v1/systemone"),
}

_DEFAULT_TIMEOUT_S = 30.0

_client: httpx.AsyncClient | None = None


@dataclass(frozen=True)
class DecisionProvider:
    name: str
    """The selector prefix, and the instance pricing, budgets and usage key on."""
    provider: str
    """One of ``DECISION_PROVIDERS``."""
    api_key: str | None
    """``None`` for a keyless self-hosted server."""
    url: str
    timeout_s: float


class UnknownDecisionProviderError(ValueError): ...


class DecisionProviderError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        """The upstream's HTTP status, or ``None`` when no response arrived."""


def get_decision_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient()
    return _client


async def close_decision_client() -> None:
    global _client
    client, _client = _client, None
    if client is not None and not client.is_closed:
        await client.aclose()


def resolve_decision_provider(config: GatewayConfig, selector: str) -> tuple[DecisionProvider, str]:
    split = split_selector(selector)
    if split is None or split[0] not in config.decision_providers:
        configured = ", ".join(sorted(config.decision_providers)) or "none"
        msg = (
            f"Model '{selector}' does not name a configured decision provider. "
            f"Use '<provider>:<model>' with one of: {configured}."
        )
        raise UnknownDecisionProviderError(msg)
    name, model = split
    entry = config.decision_providers[name]
    return (
        decision_provider_for(
            name,
            str(entry.get("provider") or name),
            api_key=str(entry["api_key"]) if entry.get("api_key") else None,
            api_base=str(entry["api_base"]) if entry.get("api_base") else None,
            timeout_s=float(entry.get("timeout") or _DEFAULT_TIMEOUT_S),
        ),
        model,
    )


def _normalize_hosted_api_base(implementation: str, api_base: str | None) -> str | None:
    if api_base is None:
        return None
    trimmed = api_base.strip().rstrip("/")
    if not trimmed:
        return None
    lower = trimmed.lower()
    if implementation in ("llamacpp", "typesafe", "openrouter") and lower.endswith("/v1"):
        return trimmed[:-3]
    if implementation == "gemini" and lower.endswith("/v1beta"):
        return trimmed[:-7]
    return trimmed


def _validate_hosted_api_base(name: str, implementation: str, api_base: str | None, api_key: str | None) -> None:
    self_hosted = implementation in DECISION_PROVIDERS_SELF_HOSTED
    if api_base is None:
        if self_hosted:
            msg = f"Hosted decision provider '{name}' requires an api_base."
            raise UnknownDecisionProviderError(msg)
        return
    try:
        scheme = urlsplit(api_base).scheme.lower()
    except ValueError:
        scheme = ""
    if scheme != "https" and not (scheme == "http" and self_hosted and not api_key):
        msg = f"Hosted decision provider '{name}' api_base must use https when it carries an api_key."
        raise UnknownDecisionProviderError(msg)


def decision_provider_from_hosted(
    name: str,
    implementation: str,
    *,
    api_key: str | None,
    api_base: str | None,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
) -> DecisionProvider:
    if implementation not in DECISION_PROVIDERS:
        msg = (
            f"Hosted provider '{name}' uses '{implementation}', which is not a supported decision provider "
            f"(one of: {', '.join(DECISION_PROVIDERS)})."
        )
        raise UnknownDecisionProviderError(msg)
    normalized = _normalize_hosted_api_base(implementation, api_base)
    _validate_hosted_api_base(name, implementation, normalized, api_key)
    return decision_provider_for(
        name,
        implementation,
        api_key=api_key,
        api_base=normalized,
        timeout_s=timeout_s,
    )


def decision_provider_for(
    name: str, provider: str, *, api_key: str | None, api_base: str | None, timeout_s: float
) -> DecisionProvider:
    default_root, path = _ENDPOINTS[provider]
    root = str(api_base or default_root).rstrip("/")
    return DecisionProvider(name=name, provider=provider, api_key=api_key, url=f"{root}{path}", timeout_s=timeout_s)


def decision_body(request: DecisionRequest, model: str) -> dict[str, Any]:
    questions = {name: question.model_dump(exclude_none=True) for name, question in request.questions.items()}
    body: dict[str, Any] = {"model": model, "state": request.state, "questions": questions}
    if request.images:
        body["images"] = request.images
    return body


def reported_charge(response: DecisionResponse) -> Decimal | None:
    usage = response.usage
    return quantize_cost(Decimal(str(usage.cost))) if usage is not None and usage.cost is not None else None


def _gemini_text(content: object) -> str:
    """Gemini takes text where TypeSafe also takes structured JSON, which its guide says to serialize."""
    return content if isinstance(content, str) else json.dumps(content)


def _gemini_image(data_url: str) -> dict[str, str]:
    header, _, data = data_url.partition(",")
    return {"type": "image", "mime_type": header.removeprefix("data:").split(";", 1)[0], "data": data}


def _gemini_question(question: dict[str, Any]) -> dict[str, Any]:
    kind = question["type"]
    out: dict[str, Any] = {"type": kind, "instructions": _gemini_text(question["instructions"])}
    criteria = question.get("criteria")
    if kind == "noul" and isinstance(criteria, dict):
        named = {"true_description": criteria.get("true"), "false_description": criteria.get("false")}
        described = {key: _gemini_text(value) for key, value in named.items() if value is not None}
        if described:
            out["criteria"] = described
    elif kind == "choice" and isinstance(criteria, dict):
        out["criteria"] = {option: "" if text is None else _gemini_text(text) for option, text in criteria.items()}
    elif kind == "score" and isinstance(criteria, list):
        out["criteria"] = [_gemini_text(level) for level in criteria]
    return out


def _gemini_body(body: dict[str, Any]) -> dict[str, Any]:
    text = _gemini_text(body["state"])
    images = cast("list[str]", body.get("images") or [])
    payload: str | list[dict[str, str]] = (
        [{"type": "text", "text": text}, *(_gemini_image(image) for image in images)] if images else text
    )
    questions = cast("dict[str, dict[str, Any]]", body["questions"])
    return {
        "model": body["model"],
        "input": payload,
        "questions": {name: _gemini_question(question) for name, question in questions.items()},
    }


def _gemini_answer(answer: dict[str, Any], model: str, *, status_code: int) -> dict[str, Any]:
    """Gemini generates no output tokens, so total_tokens stands in for a missing input count."""
    usage = answer.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    input_tokens = usage.get("total_input_tokens")
    if input_tokens is None:
        input_tokens = usage.get("total_tokens")
    if input_tokens is None:
        msg = "gemini decisions returned an answer with no input token count"
        raise DecisionProviderError(msg, status_code=status_code)
    output_tokens = usage.get("total_output_tokens")
    return {
        "model": model,
        **answer,
        "usage": {
            **usage,
            "input_tokens": input_tokens,
            "output_tokens": 0 if output_tokens is None else output_tokens,
        },
    }


def _auth_headers(provider: DecisionProvider) -> dict[str, str]:
    if not provider.api_key:
        return {}
    if provider.provider == "gemini":
        return {"x-goog-api-key": provider.api_key}
    return {"Authorization": f"Bearer {provider.api_key}"}


async def request_decision(
    provider: DecisionProvider,
    body: dict[str, Any],
    *,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """The error names only provider and status, since an upstream error body can echo caller
    content.
    """
    http = client or get_decision_client()
    gemini = provider.provider == "gemini"
    try:
        response = await http.post(
            provider.url,
            json=_gemini_body(body) if gemini else body,
            headers=_auth_headers(provider),
            timeout=provider.timeout_s,
            # A redirect would carry the provider's key to wherever it points.
            follow_redirects=False,
        )
    except httpx.HTTPError as exc:
        msg = f"{provider.provider} decisions could not be reached: {type(exc).__name__}"
        raise DecisionProviderError(msg) from exc

    if response.status_code >= httpx.codes.MULTIPLE_CHOICES:
        msg = f"{provider.provider} decisions returned HTTP {response.status_code}"
        raise DecisionProviderError(msg, status_code=response.status_code)

    try:
        answer = response.json()
    except ValueError as exc:
        msg = f"{provider.provider} decisions returned a body that is not JSON"
        raise DecisionProviderError(msg, status_code=response.status_code) from exc
    if not isinstance(answer, dict):
        msg = f"{provider.provider} decisions returned a {type(answer).__name__} body, expected an object"
        raise DecisionProviderError(msg, status_code=response.status_code)
    if gemini:
        return _gemini_answer(answer, str(body.get("model", "")), status_code=response.status_code)
    return answer

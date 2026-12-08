"""Conservative modality facts from the effective provider request."""

from collections.abc import Mapping
from typing import Any

from gateway.ports.billing_port import InvocationFacts

# These fields do not select content or output modalities. Unknown extensions
# stay unknown until their provider contract has been reviewed.
_TEXT_OPTIONS = frozenset(
    """
model provider api_key api_base client_args timeout max_retries messages input prompt
_otari_upstream_user _otari_responses_instance _otari_conversation_cache_key
input_data system instructions stream stream_options max_tokens max_completion_tokens max_output_tokens
min_tokens temperature top_p top_k n stop stop_sequences seed frequency_penalty presence_penalty
logprobs top_logprobs logit_bias user safety_identifier metadata store prompt_cache_key
prompt_cache_retention service_tier reasoning reasoning_effort thinking verbosity
response_format output_format text tool_choice tools parallel_tool_calls functions function_call
modalities audio betas cache_control inference_geo truncation include provider_id
""".split()
)
# These integrations expose explicit text-only defaults on the supported
# generation protocols. Other integrations remain unknown until their output
# contract and conversion of unexpected media have regression coverage.
_TEXT_PROVIDERS = frozenset({"openai", "anthropic"})
_TEXT_BLOCKS = frozenset(
    {"text", "input_text", "output_text", "thinking", "redacted_thinking", "refusal", "summary_text", "reasoning_text"}
)
_NON_TEXT = {
    "image": "image",
    "image_url": "image",
    "input_image": "image",
    "audio": "audio",
    "input_audio": "audio",
    "output_audio": "audio",
    "video": "video",
    "video_url": "video",
    "input_video": "video",
    "file": "file",
    "input_file": "file",
    "document": "file",
    "container_upload": "file",
}


def _kinds(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {"text"}
    if isinstance(value, list):
        return set().union(*(_kinds(item) for item in value))
    if not isinstance(value, Mapping):
        return {"unknown"}
    kind = value.get("type")
    if kind in _NON_TEXT:
        return {_NON_TEXT[kind]}
    if kind in _TEXT_BLOCKS:
        allowed = {"type", "text", "thinking", "signature", "data", "refusal", "cache_control", "annotations"}
        return {"text"} if not value.keys() - allowed else {"unknown"}
    if kind in {"tool_use", "function_call", "function"}:
        return (
            {"text"}
            if not value.keys()
            - {"type", "id", "call_id", "name", "input", "arguments", "status", "cache_control", "function"}
            else {"unknown"}
        )
    if kind in {"tool_result", "function_call_output"}:
        allowed = {"type", "tool_use_id", "call_id", "id", "content", "output", "is_error", "cache_control", "status"}
        return _kinds(value.get("content", value.get("output"))) | ({"unknown"} if value.keys() - allowed else set())
    if kind == "reasoning":
        allowed = {"type", "id", "summary", "content", "encrypted_content", "status"}
        return (
            _kinds(value.get("summary"))
            | _kinds(value.get("content"))
            | ({"unknown"} if value.keys() - allowed else set())
        )
    if kind in {None, "message"} and "role" in value:
        result = _kinds(value.get("content"))
        if value.get("audio") is not None:
            result.add("audio")
        if value.get("attachments"):
            result.add("file")
        allowed = {
            "type",
            "id",
            "role",
            "content",
            "name",
            "tool_calls",
            "tool_call_id",
            "function_call",
            "refusal",
            "status",
            "audio",
            "attachments",
        }
        if value.keys() - allowed:
            result.add("unknown")
        for call in value.get("tool_calls") or []:
            result.update(_kinds(call))
        return result
    return {"unknown"}


class InvocationClassifier:
    """Classify protocol structures without interpreting prompt text or fetching URLs."""

    @staticmethod
    def input_kinds(fields: Mapping[str, Any]) -> frozenset[str]:
        kinds: set[str] = set()
        for key in ("messages", "input", "input_data", "prompt", "system", "instructions"):
            kinds.update(_kinds(fields.get(key)))
        if fields.get("previous_response_id") or fields.get("conversation"):
            kinds.add("unknown")
        if fields.get("container"):
            kinds.add("file")
        for tool in fields.get("tools") or []:
            if isinstance(tool, Mapping) and isinstance(tool.get("container"), Mapping):
                if tool["container"].get("file_ids"):
                    kinds.add("file")
        return frozenset(kinds)

    @classmethod
    def classify(cls, fields: Mapping[str, Any], *, provider: str) -> InvocationFacts:
        kinds = cls.input_kinds(fields)
        complete = provider in _TEXT_PROVIDERS and "unknown" not in kinds
        if any(value is not None and key not in _TEXT_OPTIONS for key, value in fields.items()):
            complete = False
        client_args = fields.get("client_args")
        if client_args and (
            not isinstance(client_args, Mapping)
            or client_args.keys() - {"timeout", "max_retries", "http_client", "base_url"}
        ):
            complete = False
        modalities = fields.get("modalities")
        output = (
            frozenset(modalities)
            if isinstance(modalities, list) and all(isinstance(v, str) for v in modalities)
            else frozenset({"text"})
        )
        if modalities is not None and (not isinstance(modalities, list) or not modalities):
            complete = False
        if fields.get("audio") is not None:
            output |= {"audio"}
        for key in ("response_format", "output_format", "text"):
            option = fields.get(key)
            if option is None:
                continue
            if not isinstance(option, Mapping):
                complete = False
                continue
            fmt = option.get("format", option)
            if not isinstance(fmt, Mapping) or fmt.get("type", "text") not in {"text", "json_object", "json_schema"}:
                complete = False
            allowed = {
                "type",
                "json_schema",
                "name",
                "schema",
                "strict",
                "description",
                "format",
                "verbosity",
                "effort",
            }
            if option.keys() - allowed or (isinstance(fmt, Mapping) and fmt.keys() - allowed):
                complete = False
        # Native tools may have inseparable provider charges or outputs. Gateway
        # tools become functions before dispatch and have their own funds gate.
        for tool in fields.get("tools") or []:
            if not isinstance(tool, Mapping) or tool.get("type", "function") != "function":
                complete = False
        return InvocationFacts("text_generation", kinds, output, complete)

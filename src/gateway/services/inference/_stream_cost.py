from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from any_llm.types.completion import ChatCompletionChunk


def is_chat_stream_cost_carrier(chunk: ChatCompletionChunk) -> bool:
    """OpenAI ends a stream with a usage-only chunk; Cohere and Gemini put usage on the chunk
    carrying finish_reason.
    """
    if chunk.usage is None:
        return False
    return not chunk.choices or any(choice.finish_reason is not None for choice in chunk.choices)

"""A deterministic stand-in agent for tests and demos, run as its own process.

It reads ``{"type": "prompt", "text": ...}`` and ``{"type": "abort"}`` lines and answers each
prompt word by word. A prompt starting ``tool:`` first runs a pretend tool; ``crash`` exits with
status 3. ``OTARI_FAKE_AGENT_DELAY`` sets the seconds between words.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from typing import Any


def _say(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


async def _turn(text: str, delay: float) -> None:
    try:
        if text.startswith("tool:"):
            _say({"type": "tool_start", "name": "bash", "summary": text.removeprefix("tool:").strip() or "true"})
            await asyncio.sleep(delay)
            _say({"type": "tool_end", "is_error": False})
        words = f"You said: {text}".split(" ")
        for index, word in enumerate(words):
            await asyncio.sleep(delay)
            _say({"type": "delta", "text": word if index == len(words) - 1 else f"{word} "})
        _say({"type": "message", "text": " ".join(words)})
        _say({"type": "turn_end", "outcome": "completed"})
    except asyncio.CancelledError:
        _say({"type": "turn_end", "outcome": "interrupted"})


async def main() -> None:
    delay = float(os.environ.get("OTARI_FAKE_AGENT_DELAY", "0.02"))
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    _say({"type": "ready", "session_id": uuid.uuid4().hex})
    turn: asyncio.Task[None] | None = None
    while line := await reader.readline():
        command = json.loads(line)
        if command.get("type") == "prompt":
            if command.get("text") == "crash":
                sys.exit(3)
            if turn is None or turn.done():
                turn = asyncio.create_task(_turn(str(command.get("text", "")), delay))
        elif command.get("type") == "abort" and turn is not None and not turn.done():
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)
    if turn is not None:
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())

"""A deterministic stand-in agent for tests and demos, run as its own process.

It reads ``{"type": "prompt", "text": ...}`` and ``{"type": "abort"}`` lines and answers each
prompt word by word. A prompt starting ``tool:`` first runs a pretend tool that reads. One starting
``change:`` first asks ``{"type": "ask", "id": ..., "name": "bash", "summary": ...}`` and runs its
pretend tool only after ``{"type": "answer", "id": ..., "allowed": true}``. ``crash`` exits with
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


async def _tool(name: str, summary: str, delay: float) -> None:
    _say({"type": "tool_start", "name": name, "summary": summary})
    await asyncio.sleep(delay)
    _say({"type": "tool_end", "is_error": False})


async def _ask(answers: dict[str, asyncio.Future[bool]], summary: str) -> bool:
    question = uuid.uuid4().hex
    answers[question] = asyncio.get_running_loop().create_future()
    _say({"type": "ask", "id": question, "name": "bash", "summary": summary})
    try:
        return await answers[question]
    finally:
        del answers[question]


async def _turn(text: str, delay: float, answers: dict[str, asyncio.Future[bool]]) -> None:
    try:
        if text.startswith("tool:"):
            await _tool("bash", text.removeprefix("tool:").strip() or "true", delay)
        elif text.startswith("change:"):
            summary = text.removeprefix("change:").strip() or "true"
            if await _ask(answers, summary):
                await _tool("bash", summary, delay)
            else:
                text = f"{text} (not allowed)"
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
    answers: dict[str, asyncio.Future[bool]] = {}
    while line := await reader.readline():
        command = json.loads(line)
        if command.get("type") == "prompt":
            if command.get("text") == "crash":
                sys.exit(3)
            if turn is None or turn.done():
                turn = asyncio.create_task(_turn(str(command.get("text", "")), delay, answers))
        elif command.get("type") == "answer":
            answer = answers.get(str(command.get("id")))
            if answer is not None and not answer.done():
                answer.set_result(command.get("allowed") is True)
        elif command.get("type") == "abort" and turn is not None and not turn.done():
            turn.cancel()
            await asyncio.gather(turn, return_exceptions=True)
    if turn is not None:
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())

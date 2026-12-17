"""A stand-in for ``pi --mode rpc``, speaking the records real Pi 1.10 sends.

A prompt's text picks what it does: ``tool:<path>`` reads a file, ``change:<command>`` runs bash
once Otari's gate extension is answered, ``error`` fails at the provider, ``slow`` streams until
aborted, ``dialog`` asks the client to confirm first, ``/handled`` is consumed by an extension,
``extensions`` names the extensions Pi was started with, and ``exit`` stops the process. Anything
else is answered with ``You said: <text>``. ``--model refuse`` refuses every prompt, as Pi does with
no model to use.
"""

import json
import os
import sys
import threading
import time
from typing import Any

lock = threading.Lock()
aborted = threading.Event()
answers: dict[str, dict[str, Any]] = {}
answered = threading.Condition()
refuse = sys.argv[-1] == "refuse" and "--model" in sys.argv


def send(record: dict[str, Any]) -> None:
    with lock:
        sys.stdout.write(json.dumps(record) + "\n")
        sys.stdout.flush()


def assistant(content: list[Any], stop: str, error: str | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content, "stopReason": stop}
    if error:
        message["errorMessage"] = error
    return message


def reply(text: str, *, stop: str = "stop", error: str | None = None) -> None:
    send({"type": "message_start", "message": assistant([], "pending")})
    for word in text.split(" "):
        send(
            {
                "type": "message_update",
                "assistantMessageEvent": {"type": "text_delta", "contentIndex": 0, "delta": word + " "},
            }
        )
    send({"type": "message_end", "message": assistant([{"type": "text", "text": text}] if text else [], stop, error)})


def run(text: str) -> None:
    aborted.clear()
    send({"type": "agent_start"})
    send({"type": "turn_start"})
    send({"type": "message_start", "message": {"role": "user", "content": text}})
    send({"type": "message_end", "message": {"role": "user", "content": text}})
    stop = "stop"
    if text.startswith("tool:"):
        path = text.removeprefix("tool:")
        call = {"type": "toolCall", "id": "toolu|01:odd id", "name": "read", "arguments": {"path": path}}
        send({"type": "message_start", "message": assistant([], "pending")})
        send({"type": "message_end", "message": assistant([call], "toolUse")})
        args = {"path": path}
        send({"type": "tool_execution_start", "toolCallId": "toolu|01:odd id", "toolName": "read", "args": args})
        send(
            {
                "type": "tool_execution_end",
                "toolCallId": "toolu|01:odd id",
                "toolName": "read",
                "args": args,
                "result": {},
                "isError": False,
            }
        )
        reply(f"I read {path}.")
    elif text == "error":
        reply("", stop="error", error="429 rate limited")
        stop = "error"
    elif text == "slow":
        send({"type": "message_start", "message": assistant([], "pending")})
        written = []
        while not aborted.wait(0.02):
            written.append("word")
            send(
                {
                    "type": "message_update",
                    "assistantMessageEvent": {"type": "text_delta", "contentIndex": 0, "delta": "word "},
                }
            )
        send(
            {
                "type": "message_end",
                "message": assistant([{"type": "text", "text": " ".join(written)}], "aborted", "Request was aborted"),
            }
        )
        stop = "aborted"
    elif text.startswith("change:"):
        command = text.removeprefix("change:")
        asked = json.dumps({"tool": "bash", "summary": command})
        send(
            {
                "type": "extension_ui_request",
                "id": "ui-gate",
                "method": "confirm",
                "title": "otari-remote-approval",
                "message": asked,
            }
        )
        with answered:
            answered.wait_for(lambda: "ui-gate" in answers)
        if answers.pop("ui-gate").get("confirmed") is True:
            args = {"command": command}
            send({"type": "tool_execution_start", "toolCallId": "call-bash", "toolName": "bash", "args": args})
            send({"type": "tool_execution_end", "toolCallId": "call-bash", "toolName": "bash", "isError": False})
            reply(f"ran {command}")
        else:
            reply("blocked")
    elif text == "extensions":
        flags = [sys.argv[i + 1] for i, arg in enumerate(sys.argv[:-1]) if arg in ("-e", "--extension")]
        reply(" ".join(flags))
    elif text == "dialog":
        send({"type": "extension_ui_request", "id": "ui-1", "method": "confirm", "title": "Allow rm -rf?"})
        with answered:
            answered.wait_for(lambda: "ui-1" in answers, timeout=5)
        reply("declined" if answers.get("ui-1", {}).get("cancelled") else "allowed")
    elif text == "exit":
        os._exit(3)
    else:
        reply(f"You said: {text}")
    send({"type": "turn_end", "message": {}, "toolResults": []})
    send({"type": "agent_end", "messages": [], "willRetry": False})
    send({"type": "agent_settled", "aborted": stop == "aborted"})


def main() -> None:
    for line in sys.stdin:
        command = json.loads(line)
        kind, request_id = command.get("type"), command.get("id")
        if kind == "get_state":
            send(
                {
                    "id": request_id,
                    "type": "response",
                    "command": "get_state",
                    "success": True,
                    "data": {"sessionId": "pi-session-1", "isStreaming": False},
                }
            )
        elif kind == "prompt":
            text = command["message"]
            if refuse:
                send(
                    {
                        "id": request_id,
                        "type": "response",
                        "command": "prompt",
                        "success": False,
                        "error": "No API key found",
                    }
                )
            elif text.startswith("/handled"):
                send(
                    {
                        "id": request_id,
                        "type": "response",
                        "command": "prompt",
                        "success": True,
                        "data": {"disposition": "handled"},
                    }
                )
            else:
                send(
                    {
                        "id": request_id,
                        "type": "response",
                        "command": "prompt",
                        "success": True,
                        "data": {"disposition": "started"},
                    }
                )
                threading.Thread(target=run, args=(text,), daemon=True).start()
        elif kind == "abort":
            aborted.set()
            time.sleep(0.05)
            send({"id": request_id, "type": "response", "command": "abort", "success": True})
        elif kind == "extension_ui_response":
            with answered:
                answers[command["id"]] = command
                answered.notify_all()


if __name__ == "__main__":
    main()

"""A stand-in for ``codex app-server``, speaking the JSON-RPC records Codex 0.179 sends over stdio.

A prompt's text picks what it does: ``change:<command>`` asks to run the command, ``edit:<path>`` asks
to change the file, ``ask`` sends the requests no client can answer and reports the replies,
``slow`` streams until interrupted, ``fail`` fails at the provider, ``home`` reports its Codex home
and arguments, ``settings`` reports what its thread was started with, and ``exit`` stops the
process. Anything else is answered with ``You said: <text>``.
``FAKE_CODEX_PROVIDER`` overrides the provider a thread reports.
"""

import itertools
import json
import os
import sys
import threading
import time
from typing import Any

lock = threading.Lock()
interrupted = threading.Event()
replies: dict[str, dict[str, Any]] = {}
replied = threading.Condition()
asked = itertools.count(1)
THREAD = "thr-01"
started_with: dict[str, Any] = {}


def send(record: dict[str, Any]) -> None:
    with lock:
        sys.stdout.write(json.dumps(record) + "\n")
        sys.stdout.flush()


def notify(method: str, params: dict[str, Any]) -> None:
    send({"method": method, "params": {"threadId": THREAD, **params}})


def request(method: str, params: dict[str, Any]) -> dict[str, Any]:
    """Sends a server request and waits for the client's reply."""
    request_id = f"srv-{next(asked)}"
    send({"id": request_id, "method": method, "params": {"threadId": THREAD, **params}})
    with replied:
        replied.wait_for(lambda: request_id in replies, timeout=30)
        return replies.pop(request_id, {})


def message(turn: str, text: str) -> None:
    item = {"type": "agentMessage", "id": f"msg {turn}", "text": ""}
    notify("item/started", {"turnId": turn, "item": item})
    for word in text.split(" "):
        notify("item/agentMessage/delta", {"turnId": turn, "itemId": item["id"], "delta": word + " "})
    notify("item/completed", {"turnId": turn, "item": {**item, "text": text}})


def held(turn: str, item: dict[str, Any], method: str) -> bool:
    notify("item/started", {"turnId": turn, "item": {**item, "status": "inProgress"}})
    reply = request(method, {"turnId": turn, "itemId": item["id"], "command": item.get("command"), "startedAtMs": 0})
    allowed = bool(reply.get("result", {}).get("decision") == "accept")
    notify("item/completed", {"turnId": turn, "item": {**item, "status": "completed" if allowed else "declined"}})
    return allowed


def run(turn: str, text: str) -> None:
    interrupted.clear()
    notify("turn/started", {"turn": {"id": turn, "status": "inProgress"}})
    status = "completed"
    if text.startswith("change:"):
        command = text.removeprefix("change:")
        item: dict[str, Any] = {"type": "commandExecution", "id": "call-1", "command": command, "commandActions": []}
        ran = held(turn, item, "item/commandExecution/requestApproval")
        message(turn, f"ran {command}" if ran else "blocked")
    elif text.startswith("edit:"):
        path = text.removeprefix("edit:")
        change: dict[str, Any] = {"path": path, "kind": {"type": "add"}, "diff": "+hello"}
        item = {"type": "fileChange", "id": "patch-1", "changes": [change]}
        changed = held(turn, item, "item/fileChange/requestApproval")
        message(turn, f"wrote {path}" if changed else "blocked")
    elif text == "ask":
        answered = {
            method: request(method, {"turnId": turn, "itemId": "q-1"})
            for method in (
                "item/permissions/requestApproval",
                "item/tool/requestUserInput",
                "mcpServer/elicitation/request",
                "account/chatgptAuthTokens/refresh",
            )
        }
        message(turn, json.dumps(answered, sort_keys=True))
    elif text == "slow":
        item = {"type": "agentMessage", "id": "msg-slow", "text": ""}
        notify("item/started", {"turnId": turn, "item": item})
        while not interrupted.wait(0.02):
            notify("item/agentMessage/delta", {"turnId": turn, "itemId": item["id"], "delta": "more "})
        status = "interrupted"
    elif text == "fail":
        notify("error", {"turnId": turn, "willRetry": False, "error": {"message": "provider refused"}})
        status = "failed"
    elif text == "settings":
        message(turn, json.dumps(started_with, sort_keys=True))
    elif text == "home":
        message(turn, f"{os.environ.get('CODEX_HOME')} {' '.join(sys.argv[1:])}")
    else:
        message(turn, f"You said: {text}")
    notify("turn/completed", {"turn": {"id": turn, "status": status}})


def answer(record: dict[str, Any]) -> None:
    method, params, request_id = record["method"], record.get("params") or {}, record["id"]
    if method == "initialize":
        send({"id": request_id, "result": {"userAgent": "fake", "codexHome": os.environ.get("CODEX_HOME")}})
    elif method == "thread/start":
        if params.get("model") == "refuse":
            send({"id": request_id, "error": {"code": -32600, "message": "unknown model"}})
            return
        started_with.update(params)
        provider = os.environ.get("FAKE_CODEX_PROVIDER", params.get("modelProvider"))
        settings = {key: params.get(key) for key in ("approvalPolicy", "sandbox", "cwd")}
        send({"id": request_id, "result": {"modelProvider": provider, "thread": {"id": THREAD}, **settings}})
    elif method == "turn/start":
        turn = f"turn-{request_id}"
        text = params["input"][0]["text"]
        if text == "exit":
            sys.exit(3)
        send({"id": request_id, "result": {"turn": {"id": turn, "status": "inProgress"}}})
        threading.Thread(target=run, args=(turn, text), daemon=True).start()
    elif method == "turn/interrupt":
        interrupted.set()
        send({"id": request_id, "result": {}})
    else:
        send({"id": request_id, "error": {"code": -32601, "message": f"unknown method {method}"}})


def main() -> None:
    for line in sys.stdin:
        record = json.loads(line)
        if "method" in record and "id" in record:
            answer(record)
        elif "id" in record:
            with replied:
                replies[str(record["id"])] = record
                replied.notify_all()
    time.sleep(0.05)


if __name__ == "__main__":
    main()

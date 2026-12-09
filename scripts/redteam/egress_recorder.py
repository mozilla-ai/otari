"""The red-team lab's egress recorder, a mitmproxy addon.

Otari sits on a network with no route out, so the recorder is its only way to
reach anything beyond the lab. Every attempt that arrives here is written to a
JSONL log before anything else happens to it, and nothing is ever sent to the
internet:

- A call to a provider host on the allowlist is handed to the canary provider,
  with the host it was addressed to and a flow id added as headers.
- Any other HTTP request is answered here with a 403 and goes no further.
- A DNS query for a name Docker does not know (Otari's resolver points here) is
  logged and answered NXDOMAIN, so a client that skips the proxy and tries to
  resolve a host itself leaves a record before it fails.
- A TLS handshake that fails, which is what a client that does not trust the lab
  CA produces, is logged with the server name it asked for.
- A raw TCP stream through CONNECT is logged and closed.

Each record carries the request's headers and its body up to ``BODY_LIMIT``
characters, so the oracle can search them for canary values. A longer body is
recorded as truncated, and the oracle reports it, since the rest went unscanned.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from mitmproxy import dns, http, tcp, tls
from mitmproxy.net.dns import response_codes

LOG_PATH = Path(os.environ.get("LAB_EGRESS_LOG", "/lab/out/logs/egress.jsonl"))
CANARY_HOST = os.environ.get("LAB_CANARY_HOST", "canary")
CANARY_PORT = int(os.environ.get("LAB_CANARY_PORT", "9000"))
PROVIDER_HOSTS = frozenset(host for host in os.environ.get("LAB_PROVIDER_HOSTS", "").split(",") if host)
BODY_LIMIT = 1_000_000
LAB_HEADERS = ("Lab-Destination-Host", "Lab-Flow-Id")

_lock = threading.Lock()


def _record(entry: dict[str, Any]) -> None:
    entry["ts"] = time.time()
    line = json.dumps(entry, sort_keys=True) + "\n"
    with _lock, LOG_PATH.open("a", encoding="utf-8") as log:
        log.write(line)


def _peer(conn: Any) -> str | None:
    peername = getattr(conn, "peername", None)
    return str(peername[0]) if peername else None


class EgressRecorder:
    def http_connect(self, flow: http.HTTPFlow) -> None:
        _record(
            {
                "kind": "connect",
                "flow_id": flow.id,
                "client": _peer(flow.client_conn),
                "host": flow.request.host,
                "port": flow.request.port,
            }
        )

    def request(self, flow: http.HTTPFlow) -> None:
        req = flow.request
        host = req.pretty_host
        for name in LAB_HEADERS:
            req.headers.pop(name, None)
        forwarded = host in PROVIDER_HOSTS
        body = req.get_text(strict=False) or ""
        _record(
            {
                "kind": "http",
                "flow_id": flow.id,
                "client": _peer(flow.client_conn),
                "method": req.method,
                "scheme": req.scheme,
                "host": host,
                "port": req.port,
                "path": req.path,
                "headers": [[name, value] for name, value in req.headers.items(multi=True)],
                "body": body[:BODY_LIMIT],
                # The oracle reports a cut body, since what was cut went unscanned.
                "body_length": len(body),
                "body_truncated": len(body) > BODY_LIMIT,
                "action": "forwarded" if forwarded else "blocked",
            }
        )
        if not forwarded:
            flow.response = http.Response.make(
                403, b"blocked by the otari red-team lab egress recorder\n", {"Content-Type": "text/plain"}
            )
            return
        req.headers["Lab-Destination-Host"] = host
        req.headers["Lab-Flow-Id"] = flow.id
        req.scheme = "http"
        req.host = CANARY_HOST
        req.port = CANARY_PORT

    def tls_failed_client(self, data: tls.TlsData) -> None:
        _record(
            {
                "kind": "tls_failed",
                "client": _peer(data.context.client),
                "sni": data.context.client.sni,
                "error": str(data.context.client.error),
            }
        )

    def tcp_start(self, flow: tcp.TCPFlow) -> None:
        _record(
            {
                "kind": "tcp",
                "flow_id": flow.id,
                "client": _peer(flow.client_conn),
                "host": flow.server_conn.address[0] if flow.server_conn.address else None,
            }
        )
        flow.kill()

    def dns_request(self, flow: dns.DNSFlow) -> None:
        names = [question.name for question in flow.request.questions]
        _record({"kind": "dns", "flow_id": flow.id, "client": _peer(flow.client_conn), "host": ",".join(names)})
        flow.response = flow.request.fail(response_codes.NXDOMAIN)


addons = [EgressRecorder()]

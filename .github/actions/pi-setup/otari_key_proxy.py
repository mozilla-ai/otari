"""Forward a loopback port to otari.ai, adding the API key the agent never sees.

Usage: otari_key_proxy.py <key-file> <port> <upstream-origin>

Only the calls pi-otari makes are forwarded, so the port cannot reach the
key's other endpoints. Responses are streamed as they arrive, which
server-sent events need, and each one ends by closing the connection.
"""

import http.client
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "authorization",
    "content-length",
}

_ALLOWED = {("POST", "/api/v1/chat/completions"), ("GET", "/api/v1/models")}


def main() -> None:
    key_file, port, origin = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with open(key_file, encoding="utf-8") as handle:
        key = handle.read().strip()
    upstream = urllib.parse.urlsplit(origin)

    class Handler(BaseHTTPRequestHandler):
        def _forward(self) -> None:
            if (self.command, urllib.parse.urlsplit(self.path).path) not in _ALLOWED:
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            headers = {name: value for name, value in self.headers.items() if name.lower() not in _HOP_BY_HOP}
            headers["Authorization"] = f"Bearer {key}"
            connection = http.client.HTTPSConnection(upstream.hostname, upstream.port or 443, timeout=600)
            try:
                try:
                    connection.request(self.command, self.path, body=body, headers=headers)
                    response = connection.getresponse()
                except OSError:
                    self.send_error(502, "otari.ai could not be reached")
                    return
                self.send_response(response.status, response.reason)
                for name, value in response.getheaders():
                    if name.lower() not in _HOP_BY_HOP:
                        self.send_header(name, value)
                self.send_header("Connection", "close")
                self.end_headers()
                while chunk := response.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                connection.close()

        do_GET = do_POST = _forward

        def log_message(self, format: str, *args: object) -> None:
            pass

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()

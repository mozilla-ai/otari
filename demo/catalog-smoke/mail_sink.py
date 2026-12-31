"""Append every mail sent to a loopback SMTP port to a file, as plain text.

    python3 mail_sink.py PORT FILE

run.sh starts it so the gateway has somewhere to deliver, and seed.py reads the
file for the links. Standard library only.
"""

from __future__ import annotations

import socketserver
import sys
from email import message_from_bytes, policy
from pathlib import Path


class Handler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        self.reply("220 sink")
        while line := self.rfile.readline():
            verb = line.strip().upper()
            if verb == b"DATA":
                self.reply("354 go ahead")
                self.keep()
                self.reply("250 ok")
            elif verb == b"QUIT":
                self.reply("221 bye")
                return
            else:
                self.reply("250 ok")

    def reply(self, line: str) -> None:
        self.wfile.write(f"{line}\r\n".encode())

    def keep(self) -> None:
        lines: list[bytes] = []
        while (line := self.rfile.readline()) and line != b".\r\n":
            # SMTP doubles a leading dot, so a lone one can end the message.
            lines.append(line.removeprefix(b"."))
        mail = message_from_bytes(b"".join(lines), policy=policy.default)
        body = mail.get_body(("plain",))
        text = body.get_content() if body else ""
        with Path(sys.argv[2]).open("a", encoding="utf-8") as out:
            out.write(f"To: {mail['To']}\nSubject: {mail['Subject']}\n\n{text}\n---\n")


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    with Server(("127.0.0.1", int(sys.argv[1])), Handler) as server:
        print(f"listening on {sys.argv[1]}", flush=True)
        server.serve_forever()

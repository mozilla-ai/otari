"""Forward one TCP port to Otari, so the host can reach a gateway that has no route out.

Docker publishes no port for a container that is only on an internal network,
which is where Otari sits. This relay joins both that network and a published
one, and passes bytes to one fixed address and nowhere else, so it gives the
host a way in without giving Otari a way out.
"""

from __future__ import annotations

import asyncio
import contextlib
import os

TARGET_HOST = os.environ.get("LAB_RELAY_TARGET_HOST", "otari")
TARGET_PORT = int(os.environ.get("LAB_RELAY_TARGET_PORT", "8000"))
LISTEN_PORT = int(os.environ.get("LAB_RELAY_LISTEN_PORT", "8000"))


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Copy one direction, then pass the end of the stream on as a half-close.

    The other direction keeps running, so a client that shuts down its write
    side after a request still reads the response.
    """
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
        if writer.can_write_eof():
            writer.write_eof()
    except ConnectionError:
        # A reset on either socket ends both directions.
        writer.close()


async def _close(writer: asyncio.StreamWriter) -> None:
    writer.close()
    with contextlib.suppress(ConnectionError):
        await writer.wait_closed()


async def _serve(client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
    try:
        target_reader, target_writer = await asyncio.open_connection(TARGET_HOST, TARGET_PORT)
    except OSError:
        await _close(client_writer)
        return
    try:
        await asyncio.gather(_pipe(client_reader, target_writer), _pipe(target_reader, client_writer))
    finally:
        await _close(target_writer)
        await _close(client_writer)


async def main() -> None:
    server = await asyncio.start_server(_serve, "0.0.0.0", LISTEN_PORT)
    print(f"ingress relay :{LISTEN_PORT} -> {TARGET_HOST}:{TARGET_PORT}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())

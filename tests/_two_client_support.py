"""A second client beside a running one, on the running one's event loop.

The database engine belongs to the process, and a connection pool to one event loop. ``TestClient`` starts a loop of
its own, so two entered side by side wait on each other's pool locks.
"""

from collections.abc import Generator
from contextlib import contextmanager

from fastapi import FastAPI
from fastapi.testclient import TestClient


def another_browser(client: TestClient) -> TestClient:
    """A client of the same running app, with a cookie jar of its own."""
    second = TestClient(client.app)
    second.portal = client.portal
    return second


@contextmanager
def another_replica(client: TestClient, app: FastAPI) -> Generator[TestClient]:
    """``app`` started and stopped beside ``client``'s, the way a second replica would be."""
    assert client.portal is not None, "enter the first client before starting a second app"
    with client.portal.wrap_async_context_manager(app.router.lifespan_context(app)):
        second = TestClient(app)
        second.portal = client.portal
        yield second

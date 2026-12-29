"""A PostgreSQL ``database_url`` whose query reaches a real server.

Often the parameters are the only reason a deployment's URL is written in
libpq's vocabulary, so they are worth proving against a server rather than only
against the kwargs a dialect would build. The container has no TLS, so the modes
that ask for it are proved by how their URL leaves this translation, which the
unit module does.
"""

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from gateway.core.database import _to_async_url

pytestmark = pytest.mark.asyncio


def _with_query(postgres_url: str, query: str) -> str:
    base, _, _existing = postgres_url.partition("?")
    return f"{base}?{query}"


def _without_query(postgres_url: str) -> str:
    """The server URL with nothing after it, whatever TEST_DATABASE_URL carried."""
    return postgres_url.partition("?")[0]


async def _scalar(database_url: str, statement: str) -> object:
    url, connect_args = _to_async_url(database_url)
    engine = create_async_engine(url, connect_args=connect_args)
    try:
        async with engine.connect() as connection:
            return (await connection.execute(text(statement))).scalar_one()
    finally:
        await engine.dispose()


async def test_application_name_reaches_the_server(postgres_url: str) -> None:
    url = _with_query(postgres_url, "application_name=otari-query-test")
    assert await _scalar(url, "SHOW application_name") == "otari-query-test"


async def test_a_url_without_a_query_connects(postgres_url: str) -> None:
    url, connect_args = _to_async_url(_without_query(postgres_url))
    assert connect_args == {}
    assert await _scalar(url, "SELECT 1") == 1


@pytest.mark.parametrize(
    "query",
    [
        "prepared_statement_cache_size=0",
        "target_session_attrs=read-write",
        "command_timeout=60",
        "ssl=disable",
    ],
)
async def test_a_parameter_the_driver_accepts_still_connects(postgres_url: str, query: str) -> None:
    """These connected before this translation existed, so it may not start refusing them."""
    assert await _scalar(_with_query(postgres_url, query), "SELECT 1") == 1

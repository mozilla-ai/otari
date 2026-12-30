"""What only PostgreSQL does. The tests that need the database run when ``ANY_VECTOR_PGVECTOR_URL`` names one:

    docker run -d -p 127.0.0.1:5432:5432 -e POSTGRES_PASSWORD=test pgvector/pgvector:pg17
    ANY_VECTOR_PGVECTOR_URL='postgresql://postgres@127.0.0.1:5432/postgres?sslmode=disable' \\
        ANY_VECTOR_PGVECTOR_PASSWORD=test pytest any-vector/tests

The user must be a superuser, since the tests make databases and roles, all named ``anyvector_test_<random>``.
"""

import asyncio
import dataclasses
import json
import os
import random
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import asyncpg  # type: ignore[import-untyped]
import httpx
import pytest
import pytest_asyncio
from postgres_fake import certificate_for, tls_relay

from any_vector import (
    AnyVector,
    AuthenticationError,
    Capability,
    DimensionMismatchError,
    Distance,
    KeywordIndexError,
    MissingSettingError,
    NotFoundError,
    Point,
    ProviderError,
    and_,
    eq,
    in_,
    or_,
)
from any_vector._types import check_collection
from any_vector.postgres import PostgresAddress, PostgresPools
from any_vector.providers.pgvector import Conditions, PgvectorProvider, index_name, quoted, storable, table_name

HOSTILE = [
    "'; DROP TABLE docs; --",
    '"; DROP TABLE docs; --',
    "\\'; SELECT pg_sleep(9) --",
    "$1",
    "$$",
    "%s",
    "{}",
    '{"a": 1}',
    "null",
    "true",
    "1",
    "",
    " ",
    "é\u202e🎉",
    "a\nb\tc",
    "' | '!word",
    "word:*",
    "a & !b <-> c",
    "\\",
    "\\\\'",
]


# Without a database


def _create(**kwargs: Any) -> AnyVector:
    settings: dict[str, Any] = {"api_base": "postgresql://u@h/db", "api_key": "secret"}
    return AnyVector.create("pgvector", **(settings | kwargs))


def test_a_filter_puts_every_value_in_a_parameter() -> None:
    conditions = Conditions(first=3)
    sql = conditions.sql(and_(eq("a", HOSTILE[0]), or_(in_("b", ["x", HOSTILE[1]]), eq("c", True), eq("d", 7))))
    assert sql == (
        "((metadata -> 'a') = $3::text::jsonb AND ((metadata -> 'b') = ANY($4::text[]::jsonb[]) "
        "OR (metadata -> 'c') = $5::text::jsonb OR (metadata -> 'd') = $6::text::jsonb))"
    )
    assert conditions.values == [json.dumps(HOSTILE[0]), ['"x"', json.dumps(HOSTILE[1])], "true", "7"]


def test_names_too_long_for_postgresql_stay_apart() -> None:
    one, two = table_name("a" * 127 + "1"), table_name("a" * 127 + "2")
    assert one != two
    names = [one, index_name(one, "embedding"), index_name(one, "keywords"), index_name(one, "metadata", "k" * 64)]
    assert all(len(name) <= 63 for name in names) and len(set(names)) == 4
    assert table_name("short") == "short"


@pytest.mark.parametrize("table", ["docs", "a" * 63, table_name("a" * 128)])
def test_no_collection_can_have_an_indexs_name(table: str) -> None:
    for name in (index_name(table, "pkey"), index_name(table, "embedding"), index_name(table, "metadata", "k" * 64)):
        assert len(name) <= 63
        with pytest.raises(ValueError):
            check_collection(name)
    with pytest.raises(ValueError):
        check_collection(table_name("a" * 128))


def test_two_pairs_of_table_and_key_never_share_an_index_name() -> None:
    pairs = [("a", "b_metadata_c"), ("a_metadata_b", "c"), ("a", "embedding"), ("a" * 60, "k1"), ("a" * 60, "k2")]
    names = {index_name(table, "metadata", key) for table, key in pairs} | {index_name("a", "embedding")}
    assert len(names) == len(pairs) + 1


def test_identifiers_and_text_are_made_safe() -> None:
    assert quoted('a"; DROP') == '"a""; DROP"'
    assert storable("a\0b\ud800") == "ab?"


@pytest.mark.parametrize(
    "settings",
    [
        {"api_base": "http://h:5432"},
        {"api_base": "postgresql://u:secret@h/db"},
        {"api_key": "sec\0ret"},
        {"ca_certificate": "secret"},
        {"client": httpx.AsyncClient()},
        {"api_base": "postgresql://u@h/db?sslmode=disable", "client": PostgresPools(verified_only=True)},
    ],
)
def test_settings_that_cannot_work_are_refused_when_it_is_built(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError) as refused:
        _create(**settings)
    assert "secret" not in str(refused.value)


def test_a_password_is_required() -> None:
    with pytest.raises(MissingSettingError):
        _create(api_key=None)


def test_a_provider_reached_over_http_refuses_what_only_postgresql_takes() -> None:
    settings: list[dict[str, Any]] = [{"client": PostgresPools()}, {"ca_certificate": "x"}]
    for extra in settings:
        with pytest.raises(ValueError):
            AnyVector.create("qdrant", api_base="http://h", **extra)


# With one


@dataclasses.dataclass
class Database:
    address: PostgresAddress
    password: str
    pools: PostgresPools
    admin: Any

    def store(self, *, password: str | None = None, **changes: Any) -> AnyVector:
        address = dataclasses.replace(self.address, **changes)
        key = self.password if password is None else password
        return AnyVector.create("pgvector", api_base=str(address), api_key=key, client=self.pools)

    async def connect(self, **changes: Any) -> Any:
        address = dataclasses.replace(self.address, **changes)
        return await asyncpg.connect(
            host=address.host,
            port=address.port,
            user=address.user,
            password=self.password,
            database=address.database,
            ssl="disable" if address.sslmode == "disable" else "require",
            statement_cache_size=0,
        )


@pytest_asyncio.fixture
async def database() -> AsyncIterator[Database]:
    """A database of its own with the extension in it, and ``admin`` signed in to it."""
    url = os.environ.get("ANY_VECTOR_PGVECTOR_URL")
    if not url:
        pytest.skip("set ANY_VECTOR_PGVECTOR_URL to run against a live PostgreSQL")
    name = f"anyvector_test_{uuid.uuid4().hex[:12]}"
    given = Database(PostgresAddress.parse(url), os.environ["ANY_VECTOR_PGVECTOR_PASSWORD"], PostgresPools(), None)
    root = await given.connect()
    await root.execute(f"CREATE DATABASE {name}")
    made = dataclasses.replace(given, address=dataclasses.replace(given.address, database=name))
    try:
        made.admin = await made.connect()
        await made.admin.execute("CREATE EXTENSION vector")
        yield made
    finally:
        await made.pools.aclose()
        if made.admin is not None:
            await made.admin.close()
        await root.execute(f"DROP DATABASE {name} WITH (FORCE)")
        await root.execute(f"DROP ROLE IF EXISTS {name}")
        await root.close()


async def _indexes(database: Database, table: str) -> set[str]:
    rows = await database.admin.fetch(
        "SELECT indexname FROM pg_indexes WHERE schemaname = 'otari' AND tablename = $1", table
    )
    return {row["indexname"] for row in rows}


def _points(count: int, dimension: int = 3, **metadata: Any) -> list[Point]:
    chance = random.Random(1)
    return [
        Point(
            id=f"{i}",
            vector=[chance.random() for _ in range(dimension)],
            text=f"word{i}",
            metadata={"n": i, **metadata},
        )
        for i in range(count)
    ]


@pytest.mark.asyncio
async def test_hostile_text_is_only_ever_data(database: Database) -> None:
    store = database.store(schema='we"ird; DROP SCHEMA public; --')
    await store.create_collection("docs", dimension=2, indexed_keys=["tag"])
    points = [
        Point(id=text or "empty", vector=[1.0, float(i)], text=text, metadata={"tag": text})
        for i, text in enumerate(HOSTILE)
    ]
    await store.upsert("docs", points)
    for point in points:
        only = eq("tag", point.metadata["tag"])  # type: ignore[arg-type]
        assert await store.count("docs", only) == 1
        assert [hit.id for hit in await store.search("docs", [1.0, 0.0], limit=5, filter=only)] == [point.id]
        assert [record.text for record in await store.fetch("docs", [point.id])] == [point.text]
        if point.text.strip():
            await store.keyword_search("docs", point.text, limit=5)
            await store.hybrid_search("docs", [1.0, 0.0], point.text, limit=5, filter=only)
    assert await store.count("docs", in_("tag", HOSTILE)) == len(HOSTILE)
    for point in points:
        await store.delete_where("docs", eq("tag", point.metadata["tag"]))  # type: ignore[arg-type]
    assert await store.count("docs") == 0


@pytest.mark.asyncio
async def test_a_keyword_query_is_words_and_never_operators(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=2)
    await store.upsert(
        "docs",
        [
            Point(id="a", vector=[1.0, 0.0], text="alpha it's here"),
            Point(id="b", vector=[1.0, 0.0], text="beta"),
        ],
    )

    async def found(query: str) -> set[str]:
        return {hit.id for hit in await store.keyword_search("docs", query, limit=5)}

    assert await found("!alpha") == {"a"}
    assert await found("alpha & beta") == {"a", "b"}
    assert await found("alph:*") == set()
    assert await found("...") == set()


@pytest.mark.asyncio
async def test_english_stop_words_are_dropped_unless_the_query_is_nothing_else(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=2)
    await store.upsert(
        "docs",
        [Point(id="a", vector=[1.0, 0.0], text="the who"), Point(id="b", vector=[1.0, 0.0], text="refund policy")],
    )
    assert [hit.id for hit in await store.keyword_search("docs", "what is the refund", limit=5)] == ["b"]
    assert [hit.id for hit in await store.keyword_search("docs", "the who", limit=5)] == ["a"]


@pytest.mark.asyncio
async def test_a_language_stems_and_cannot_change_under_a_collection(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=2, keyword_language="french")
    await store.upsert("docs", [Point(id="a", vector=[1.0, 0.0], text="les remboursements")])
    assert [hit.id for hit in await store.keyword_search("docs", "remboursement", limit=5)] == ["a"]
    with pytest.raises(KeywordIndexError):
        await store.create_collection("docs", dimension=2)
    with pytest.raises(ValueError):
        await store.create_collection("other", dimension=2, keyword_language="klingon")


@pytest.mark.parametrize(("limit", "every"), [(50, 40), (200, 1), (30, 10)])
@pytest.mark.asyncio
async def test_a_filtered_search_fills_its_limit(database: Database, limit: int, every: int) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=8, indexed_keys=["group"])
    points = [
        point.model_copy(update={"metadata": {"group": str(i % every)}}) for i, point in enumerate(_points(2_000, 8))
    ]
    await store.upsert("docs", points)
    await database.admin.execute("ANALYZE")
    hits = await store.search("docs", [0.5] * 8, limit=limit, filter=eq("group", "0"))
    assert len(hits) == min(limit, 2_000 // every)
    assert {hit.metadata["group"] for hit in hits} == {"0"}
    assert [hit.score for hit in hits] == sorted((hit.score for hit in hits), reverse=True)


@pytest.mark.parametrize(("dimension", "type"), [(2_000, "vector"), (2_001, "halfvec"), (4_000, "halfvec")])
@pytest.mark.parametrize("distance", list(Distance))
@pytest.mark.asyncio
async def test_wide_vectors_are_indexed(database: Database, dimension: int, type: str, distance: Distance) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=dimension, distance=distance)
    points = _points(3, dimension)
    await store.upsert("docs", points)
    assert (await store.search("docs", points[1].vector, limit=3))[0].id in {"0", "1", "2"}
    row = await database.admin.fetchrow(
        "SELECT format_type(atttypid, atttypmod) AS type FROM pg_attribute "
        "WHERE attrelid = 'otari.docs'::regclass AND attname = 'embedding'"
    )
    assert row["type"] == f"{type}({dimension})"


@pytest.mark.asyncio
async def test_a_collection_wider_than_the_index_takes_is_refused(database: Database) -> None:
    with pytest.raises(ValueError, match="at most 4000"):
        await database.store().create_collection("docs", dimension=4_001)


@pytest.mark.asyncio
async def test_a_batch_of_another_dimension_writes_nothing(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=3)
    with pytest.raises(DimensionMismatchError):
        await store.upsert("docs", [*_points(1), Point(id="x", vector=[1.0], text="")])
    assert await store.count("docs") == 0


@pytest.mark.asyncio
async def test_a_table_somebody_else_made_is_left_alone(database: Database) -> None:
    await database.admin.execute("CREATE SCHEMA otari; CREATE TABLE otari.docs (id text, embedding vector(3))")
    await database.admin.execute("CREATE VIEW otari.seen AS SELECT 1 AS one; COMMENT ON TABLE otari.docs IS 'mine'")
    store = database.store()
    for call in (
        store.create_collection("docs", dimension=3),
        store.drop_collection("docs"),
        store.drop_collection("seen"),
        store.upsert("docs", _points(1)),
        store.search("docs", [1.0, 0.0, 0.0], limit=1),
    ):
        with pytest.raises(ProviderError) as refused:
            await call
        assert refused.value.tag == "unsupported_collection"
    assert await database.admin.fetchval("SELECT count(*) FROM otari.docs") == 0


@pytest.mark.asyncio
async def test_two_schemas_of_one_database_are_apart(database: Database) -> None:
    one, two = database.store(schema="one"), database.store(schema="Two")
    await one.create_collection("docs", dimension=3)
    with pytest.raises(NotFoundError):
        await two.describe_collection("docs")
    assert await two.drop_collection("docs") is False
    assert (await one.describe_collection("docs")).count == 0


@pytest.mark.parametrize("dimension", [3, 2_001])
@pytest.mark.asyncio
async def test_a_collection_may_have_the_name_of_a_type_of_the_extension(database: Database, dimension: int) -> None:
    store = database.store()
    for name in ("vector", "halfvec", "docs"):
        await store.create_collection(name, dimension=dimension)
    for name in ("vector", "halfvec", "docs"):
        await store.upsert(name, _points(2, dimension))
        assert len(await store.search(name, [1.0] * dimension, limit=5)) == 2
        assert len(await store.hybrid_search(name, [1.0] * dimension, "word1", limit=5)) == 2


@pytest.mark.asyncio
async def test_a_hybrid_search_drops_a_point_changed_since_it_was_ranked(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=3)
    await store.upsert("docs", _points(2, team="a"))
    ranked = PgvectorProvider._matching

    async def then_changed(*args: Any) -> list[Any]:
        rows = await ranked(*args)
        await database.admin.execute("""UPDATE otari.docs SET metadata = '{"team": "b"}' WHERE id = '1'""")
        return rows

    monkeypatch.setattr(PgvectorProvider, "_matching", then_changed)
    hits = await store.hybrid_search("docs", [1.0, 0.0, 0.0], "word1", limit=5, filter=eq("team", "a"))
    assert [hit.id for hit in hits] == ["0"]


@pytest.mark.asyncio
async def test_a_vector_of_zeros_is_the_worst_match_by_cosine(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=2)
    vectors = {"zeros": [0.0, 0.0], "away": [-1.0, 0.1], "same": [1.0, 0.0]}
    await store.upsert("docs", [Point(id=id, vector=vector, text="") for id, vector in vectors.items()])
    hits = await store.search("docs", [1.0, 0.0], limit=3)
    assert [hit.id for hit in hits] == ["same", "away", "zeros"]
    assert hits[1].score > hits[2].score == -1.0


@pytest.mark.asyncio
async def test_text_postgresql_cannot_hold_is_cleaned_and_such_an_id_refused(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=2)
    await store.upsert("docs", [Point(id="a", vector=[1.0, 0.0], text="a\0b\ud800", metadata={"k": "x\0y"})])
    (record,) = await store.fetch("docs", ["a"])
    assert (record.text, record.metadata) == ("ab?", {"k": "xy"})
    assert await store.count("docs", eq("k", "x\0y")) == 1
    for call in (store.fetch("docs", ["a\0"]), store.delete("docs", ["a\0"])):
        with pytest.raises(ValueError):
            await call


@pytest.mark.asyncio
async def test_an_index_added_later_is_used_for_the_filter(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=3)
    await store.ensure_indexes("docs", ["file_id"])
    await store.ensure_indexes("docs", ["file_id"])
    assert await _indexes(database, "docs") == {"docs:pkey", "docs:embedding", "docs:keywords", "docs:metadata:file_id"}


@pytest.mark.asyncio
async def test_a_collection_may_be_named_as_if_it_were_anothers_index(database: Database) -> None:
    store = database.store()
    names = ["docs", "docs_pkey", "docs_embedding_idx", "docs_keywords_idx", "docs_metadata_file_id_idx"]
    for name in names:
        await store.create_collection(name, dimension=3, indexed_keys=["file_id"])
        await store.upsert(name, _points(2))
    for name in names:
        assert await store.count(name) == 2
        assert len(await _indexes(database, name)) == 4


@pytest.mark.asyncio
async def test_each_collection_gets_its_own_index_whatever_the_names_join_to(database: Database) -> None:
    store = database.store()
    long = "a" * 128
    wanted = {"a": "b_metadata_c", "a_metadata_b": "c", long: "k" * 64, long[:-1]: "k" * 64}
    for name, key in wanted.items():
        await store.create_collection(name, dimension=3)
        await store.ensure_indexes(name, [key])
    for name, key in wanted.items():
        assert index_name(table_name(name), "metadata", key) in await _indexes(database, table_name(name))


@pytest.mark.asyncio
async def test_a_name_taken_by_another_tables_index_is_not_taken_for_ours(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=3)
    await database.admin.execute(
        'CREATE TABLE otari.other (id int); CREATE INDEX "docs:metadata:file_id" ON otari.other (id)'
    )
    with pytest.raises(ProviderError):
        await store.ensure_indexes("docs", ["file_id"])
    await database.admin.execute("DROP TABLE otari.other")
    await store.ensure_indexes("docs", ["file_id"])
    assert "docs:metadata:file_id" in await _indexes(database, "docs")


@pytest.mark.asyncio
async def test_calls_asking_for_one_index_at_once_all_succeed(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=3)
    await asyncio.gather(*(store.ensure_indexes("docs", ["file_id", "team"]) for _ in range(8)))
    assert len(await _indexes(database, "docs")) == 5


@pytest.mark.asyncio
async def test_the_connection_test_says_what_is_missing(database: Database) -> None:
    store = database.store()
    assert await store.probe() == frozenset(Capability)

    async def tag(**changes: Any) -> str:
        with pytest.raises(ProviderError) as failed:
            await database.store(**changes).probe()
        return failed.value.tag

    assert await tag(password="wrong") == AuthenticationError("p", None).tag
    assert await tag(database="anyvector_no_such_database") == "database_not_found"

    role = database.address.database
    password = await database.admin.fetchval("SELECT quote_literal($1::text)", database.password)
    await database.admin.execute(f"CREATE ROLE {role} LOGIN PASSWORD {password}")
    assert await tag(user=role) == "permission_denied"
    await database.admin.execute(f"CREATE SCHEMA otari; GRANT USAGE ON SCHEMA otari TO {role}")
    assert await tag(user=role) == "permission_denied"
    await database.admin.execute(f"GRANT CREATE ON SCHEMA otari TO {role}")
    limited = database.store(user=role)
    await limited.probe()
    await limited.create_collection("docs", dimension=3, indexed_keys=["n"])
    await limited.upsert("docs", _points(3))
    assert await limited.count("docs") == 3
    await database.admin.execute(f"ALTER ROLE {role} SET default_transaction_read_only = on")
    await database.pools.aclose()
    database.pools = PostgresPools()
    assert await tag(user=role) == "read_only"
    await database.admin.execute(f"ALTER ROLE {role} RESET default_transaction_read_only")
    await database.admin.execute("CREATE SCHEMA hidden; ALTER EXTENSION vector SET SCHEMA hidden")
    await database.pools.aclose()
    database.pools = PostgresPools()
    assert await tag(user=role) == "permission_denied"

    await database.admin.execute("DROP EXTENSION vector CASCADE")
    assert await tag() == "extension_missing"


@pytest.mark.asyncio
async def test_a_pgvector_too_old_is_named(database: Database) -> None:
    await database.admin.execute("UPDATE pg_extension SET extversion = '0.7.4' WHERE extname = 'vector'")
    with pytest.raises(ProviderError) as failed:
        await database.store().probe()
    assert failed.value.tag == "extension_too_old"


@pytest.mark.asyncio
async def test_an_extension_in_a_schema_of_its_own_is_found(database: Database) -> None:
    await database.admin.execute("CREATE SCHEMA extensions; ALTER EXTENSION vector SET SCHEMA extensions")
    store = database.store()
    await store.create_collection("docs", dimension=3)
    await store.upsert("docs", _points(2))
    assert len(await store.search("docs", [1.0, 0.0, 0.0], limit=5)) == 2
    await database.admin.execute("ALTER EXTENSION vector SET SCHEMA public")
    assert len(await store.search("docs", [1.0, 0.0, 0.0], limit=5)) == 2
    await database.admin.execute("CREATE SCHEMA brief; ALTER EXTENSION vector SET SCHEMA brief")
    assert len(await store.search("docs", [1.0, 0.0, 0.0], limit=5)) == 2
    await database.admin.execute("ALTER EXTENSION vector SET SCHEMA public; DROP SCHEMA brief")
    assert len(await store.search("docs", [1.0, 0.0, 0.0], limit=5)) == 2


@pytest.mark.asyncio
async def test_callers_creating_one_collection_agree_whatever_isolation_the_role_has(database: Database) -> None:
    name = database.address.database
    await database.admin.execute(f"ALTER DATABASE {name} SET default_transaction_isolation = 'repeatable read'")
    made = await asyncio.gather(*(database.store().create_collection("docs", dimension=3) for _ in range(4)))
    assert {info.dimension for info in made} == {3}


@pytest.mark.parametrize(
    "bad",
    [
        {"text": "x" * 66_000},
        {"metadata": {"n": "x" * 66_000}},
        {"text": "x" * 40_000, "metadata": {"n": "x" * 30_000}},
        {"metadata": {f"n{n}": 1e300 for n in range(300)}},
        {"metadata": {f"n{n}": 0 for n in range(1_001)}},
    ],
)
@pytest.mark.asyncio
async def test_one_point_too_long_leaves_the_others_unwritten(database: Database, bad: dict[str, Any]) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=3)
    with pytest.raises(ValueError, match="at most"):
        await store.upsert("docs", [*_points(300), Point(id="bad", vector=[1.0, 0.0, 0.0], **bad)])
    assert await store.count("docs") == 0


@pytest.mark.asyncio
async def test_a_text_at_the_limit_named_fits_beside_long_metadata(database: Database) -> None:
    store = database.store()
    most = store.metadata.max_text_bytes
    assert most is not None
    await store.create_collection("docs", dimension=3)
    metadata: dict[str, str | int | float | bool] = {f"k{n:063}": "x" * 512 for n in range(16)}
    points = [Point(id=c, vector=[1.0, 0.0, 0.0], text=c * (most // len(c.encode())), metadata=metadata) for c in "a漢"]
    await store.upsert("docs", points)
    assert await store.count("docs") == 2


@pytest.mark.asyncio
async def test_as_many_of_the_longest_points_as_a_search_asks_for_are_written_and_read_back(
    database: Database, tmp_path: Path
) -> None:
    certificate = certificate_for("localhost", tmp_path)
    async with tls_relay(certificate.server_context, database.address.host, database.address.port) as port:
        store = AnyVector.create(
            "pgvector",
            api_base=str(dataclasses.replace(database.address, host="localhost", port=port, sslmode="verify-full")),
            api_key=database.password,
            ca_certificate=certificate.pem,
        )
        async with store:
            await store.create_collection("docs", dimension=3)
            points = [
                Point(id=f"{n % 200:03}", vector=[1.0, 0.0, n], text=str(n), metadata={"n": "x" * 65_521})
                for n in range(201)
            ]
            points = [point.model_copy(update={"text": point.text.ljust(3)}) for point in points]
            with pytest.raises(ValueError, match="at most 65536"):
                await store.upsert("docs", [points[0].model_copy(update={"text": "12345"})])
            await store.upsert("docs", points)
            hits = await store.search("docs", [1.0, 0.0, 0.0], limit=200)
            assert len(hits) == 200
            assert (await store.fetch("docs", ["000"]))[0].text == "200"


@pytest.mark.asyncio
async def test_a_number_comes_back_as_it_was(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=3)
    given: dict[str, str | int | float | bool] = {
        "a": 1e300,
        "b": -1e-300,
        "c": 5.0,
        "d": 0.1,
        "e": 10**30,
        "f": True,
        "g": 1e16,
        "h": -0.0,
    }
    await store.upsert("docs", [Point(id="1", vector=[1.0, 0.0, 0.0], metadata=given)])
    found = (await store.fetch("docs", ["1"]))[0].metadata
    assert found == given
    assert {key: type(value) for key, value in found.items()} == {key: type(value) for key, value in given.items()}


@pytest.mark.asyncio
async def test_every_call_gets_through_the_check_on_what_a_server_sends(database: Database, tmp_path: Path) -> None:
    certificate = certificate_for("localhost", tmp_path)
    async with tls_relay(certificate.server_context, database.address.host, database.address.port) as port:
        address = dataclasses.replace(database.address, host="localhost", port=port, sslmode="verify-full")
        async with AnyVector.create(
            "pgvector", api_base=str(address), api_key=database.password, ca_certificate=certificate.pem
        ) as store:
            await store.probe()
            await store.create_collection("docs", dimension=3, indexed_keys=["n"])
            await store.upsert("docs", _points(300))
            assert (await store.describe_collection("docs")).count == 300
            for hits in (
                await store.search("docs", [1.0, 0.0, 0.0], limit=200, filter=eq("n", 1)),
                await store.search("docs", [1.0, 0.0, 0.0], limit=200),
                await store.keyword_search("docs", "word7", limit=5),
                await store.hybrid_search("docs", [1.0, 0.0, 0.0], "word7", limit=5),
            ):
                assert hits
            (record,) = await store.fetch("docs", [_points(1)[0].id])
            assert record.vector == pytest.approx(_points(1)[0].vector, abs=1e-6)
            await store.delete("docs", [record.id])
            await store.delete_where("docs", eq("n", 1))
            with pytest.raises(NotFoundError):
                await store.count("missing")
            await store.drop_collection("docs")


@pytest.mark.asyncio
async def test_no_call_leaves_a_transaction_open(database: Database) -> None:
    store = database.store()
    await store.create_collection("docs", dimension=3)
    with pytest.raises(NotFoundError):
        await store.describe_collection("missing")
    with pytest.raises(DimensionMismatchError):
        await store.search("docs", [1.0], limit=1)
    states = await database.admin.fetch(
        "SELECT state FROM pg_stat_activity WHERE application_name = 'any-vector' AND datname = current_database()"
    )
    assert {row["state"] for row in states} == {"idle"}

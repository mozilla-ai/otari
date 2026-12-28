"""PostgreSQL with the pgvector extension: a collection is a table.

The extension is never installed here, since stock PostgreSQL wants a superuser for it. What a collection was made
with is kept in the table's comment, so a table without one is somebody else's and is left alone.
"""

import asyncio
import hashlib
import json
import math
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import httpx
from pydantic import ValidationError

from any_vector._api import AnyVector
from any_vector._errors import (
    DimensionMismatchError,
    DistanceMismatchError,
    KeywordIndexError,
    NotFoundError,
    ProviderError,
)
from any_vector._types import (
    And,
    Capability,
    CollectionInfo,
    Distance,
    Eq,
    Filter,
    Hit,
    In,
    Or,
    Point,
    ProviderMetadata,
    Record,
)
from any_vector.postgres import (
    VERIFYING_SSL_MODES,
    PostgresAddress,
    PostgresPools,
    PostgresServer,
    Session,
    check_ca_certificate,
)

NAME = "pgvector"
MINIMUM_VERSION = (0, 8, 0)
"""The first pgvector whose index scan goes on until enough rows pass the filter."""

UPSERT_BATCH = 256
# The widest each type may be under an HNSW index.
VECTOR_DIMENSIONS = 2_000
MAX_DIMENSION = 4_000
CANDIDATE_FACTOR = 4
CANDIDATE_MIN = 20
_MIN_EF_SEARCH = 100
_MAX_EF_SEARCH = 1_000
_MAX_IDENTIFIER = 63
MAX_POINT_BYTES = 64 * 1024
"""For the id, text and metadata of a point, so that 200 of the longest fit in ``MAX_ROWS_BYTES``."""
MAX_TEXT_BYTES = 32 * 1024
"""The text a caller can count on, which leaves the other half of ``MAX_POINT_BYTES`` to the id and metadata."""
MAX_METADATA_KEYS = 1_000
# PostgreSQL writes a component in at most 16 characters.
_MAX_VECTOR_CHARS = 32 * MAX_DIMENSION
_BATCH_BYTES = 4 * 1024 * 1024
_MAX_COMMENT_CHARS = 1_024

_OPERATORS = {Distance.COSINE: "<=>", Distance.DOT: "<#>", Distance.EUCLIDEAN: "<->"}
_OPCLASSES = {Distance.COSINE: "cosine_ops", Distance.DOT: "ip_ops", Distance.EUCLIDEAN: "l2_ops"}
_VERSION = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")
# The text search configurations every PostgreSQL from 14 on ships.
LANGUAGES = frozenset(
    "arabic armenian basque catalan danish dutch english finnish french german greek hindi hungarian indonesian "
    "irish italian lithuanian nepali norwegian portuguese romanian russian serbian spanish swedish tamil turkish "
    "yiddish".split()
)


def quoted(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _literal(text: str) -> str:
    """Only for text this module made: values go in as parameters."""
    return "'" + text.replace("'", "''") + "'"


def _shortened(name: str) -> str:
    """PostgreSQL cuts a longer name without a word, so two long names could meet on one table.

    The colon, which neither a collection's name nor a metadata key can hold, keeps a shortened name from being
    another's whole one.
    """
    if len(name) <= _MAX_IDENTIFIER:
        return name
    return f"{name[: _MAX_IDENTIFIER - 17]}:{hashlib.sha256(name.encode()).hexdigest()[:16]}"


def table_name(collection: str) -> str:
    return _shortened(collection)


def index_name(table: str, *what: str) -> str:
    """Tables and indexes share one set of names in a schema: the colons keep these apart from any collection's."""
    return _shortened(":".join((table, *what)))


def storable(text: str) -> str:
    """PostgreSQL's text holds neither NUL nor half a surrogate pair, both of which extracted text can carry."""
    return text.replace("\0", "").encode("utf-8", "replace").decode()


class Conditions:
    """A filter as SQL, its values gathered as parameters numbered from ``first``."""

    def __init__(self, first: int) -> None:
        self._first = first
        self.values: list[Any] = []

    def _parameter(self, value: Any) -> str:
        self.values.append(value)
        return f"${self._first + len(self.values) - 1}"

    def sql(self, filter: Filter) -> str:
        match filter:
            case Eq(key=key, value=value):
                return f"(metadata -> {_literal(key)}) = {self._parameter(_json(value))}::text::jsonb"
            case In(key=key, values=values):
                listed = self._parameter([_json(value) for value in values])
                return f"(metadata -> {_literal(key)}) = ANY({listed}::text[]::jsonb[])"
            case And(clauses=clauses):
                return "(" + " AND ".join(self.sql(clause) for clause in clauses) + ")"
            case Or(clauses=clauses):
                return "(" + " OR ".join(self.sql(clause) for clause in clauses) + ")"
        raise TypeError("not a filter")  # pragma: no cover


def _json(value: Any) -> str:
    return json.dumps(storable(value) if isinstance(value, str) else value)


def _literal_vector(vector: list[float]) -> str:
    return f"[{','.join(map(repr, vector))}]"


def _where(filter: Filter | None, *more: str, first: int) -> tuple[str, list[Any]]:
    conditions = Conditions(first)
    clauses = [*more, *([] if filter is None else [conditions.sql(filter)])]
    return (f" WHERE {' AND '.join(clauses)}" if clauses else ""), conditions.values


@dataclass(frozen=True)
class _Table:
    sql: str
    name: str
    type: str
    dimension: int
    distance: Distance
    language: str | None


type _Row = tuple[str, str, str, str]


class PgvectorProvider(AnyVector):
    METADATA = ProviderMetadata(
        name=NAME,
        description="PostgreSQL with the pgvector extension, self-hosted or from a provider.",
        doc_url="https://github.com/pgvector/pgvector",
        requires_api_key=True,
        tier="production",
        capabilities=frozenset(Capability),
        max_dimension=MAX_DIMENSION,
        upsert_batch=UPSERT_BATCH,
        transport="postgres",
        max_text_bytes=MAX_TEXT_BYTES,
    )

    _address: PostgresAddress

    def _checked_address(self, api_base: str) -> str:
        self._address = PostgresAddress.parse(api_base)
        return str(self._address)

    def _connect(self, client: httpx.AsyncClient | PostgresPools | None, ca_certificate: str | None) -> None:
        if client is not None and not isinstance(client, PostgresPools):
            raise ValueError(f"{NAME} is reached through PostgresPools, not an HTTP client")
        assert self._api_key is not None
        if "\0" in self._api_key:
            raise ValueError("api_key must not hold a NUL character")
        if ca_certificate is not None and self._address.sslmode not in VERIFYING_SSL_MODES:
            raise ValueError("ca_certificate is read only with sslmode verify-ca or verify-full")
        certificate = None if ca_certificate is None else check_ca_certificate(ca_certificate)
        self._server = PostgresServer(self._address, self._api_key, certificate)
        self._own_pools = PostgresPools() if client is None else None
        self._pools = client if client is not None else self._own_pools
        assert self._pools is not None
        self._pools.check(self._address)

    async def aclose(self) -> None:
        if self._own_pools is not None:
            await self._own_pools.aclose()

    async def _require(self, capability: Capability) -> None:
        """Every server that can be used at all has every capability, so unless the host declared fewer there is
        nothing to ask it."""
        if self._declared is not None or capability not in self.METADATA.capabilities:
            await super()._require(capability)

    async def _run[T](self, work: Callable[[Session], Awaitable[T]], *, ends: float | None = None) -> T:
        assert self._pools is not None

        async def ready(session: Session) -> T:
            schema, _version = session.extension or await self._find_extension(session)
            # pg_catalog comes first whatever this says, so nothing in either schema stands in for a built-in.
            await session.run(f"SET LOCAL search_path = {quoted(self._address.schema)}, {quoted(schema)}")
            return await work(session)

        return await self._pools.run(NAME, self._server, ready, timeout=self._timeout, ends=ends)

    @staticmethod
    def _extensions(session: Session, name: str) -> str:
        """``name`` in the extension's schema. A collection called ``vector`` makes a type of that name in ours."""
        assert session.extension is not None
        return f"{quoted(session.extension[0])}.{name}"

    async def _find_extension(self, session: Session) -> tuple[str, tuple[int, int, int]]:
        row = await session.row(
            "SELECT n.nspname, e.extversion FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace "
            "WHERE e.extname = 'vector'"
        )
        if row is None:
            raise ProviderError(NAME, None, "extension_missing")
        found = _VERSION.match(row["extversion"])
        version = (0, 0, 0) if found is None else (int(found[1]), int(found[2]), int(found[3] or 0))
        if version < MINIMUM_VERSION:
            raise ProviderError(NAME, None, "extension_too_old")
        extension = (row["nspname"], version)
        session.extension = extension
        return extension

    async def _discover_capabilities(self) -> frozenset[Capability]:
        async def look(session: Session) -> None:
            await self._find_extension(session)
            row = await session.row(
                "SELECT current_setting('transaction_read_only') = 'on' AS read_only, "
                "CASE WHEN to_regnamespace($1::text) IS NULL "
                "THEN has_database_privilege(current_database(), 'CREATE') "
                "ELSE has_schema_privilege(to_regnamespace($1::text), 'CREATE') "
                "AND has_schema_privilege(to_regnamespace($1::text), 'USAGE') END AND has_schema_privilege("
                "(SELECT extnamespace FROM pg_extension WHERE extname = 'vector'), 'USAGE') AS may_create",
                quoted(self._address.schema),
            )
            if row["read_only"]:
                raise ProviderError(NAME, None, "read_only")
            if not row["may_create"]:
                raise ProviderError(NAME, None, "permission_denied")

        await self._run(look)
        return self.METADATA.capabilities

    async def _table(self, session: Session, collection: str) -> _Table:
        name = table_name(collection)
        row = await session.row(
            "SELECT t.typname, a.atttypmod, obj_description(c.oid, 'pg_class') AS made_with "
            "FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
            "LEFT JOIN pg_attribute a ON a.attrelid = c.oid AND a.attname = 'embedding' AND NOT a.attisdropped "
            "LEFT JOIN pg_type t ON t.oid = a.atttypid WHERE n.nspname = $1 AND c.relname = $2",
            self._address.schema,
            name,
        )
        if row is None:
            raise NotFoundError(NAME, None)
        try:
            if len(row["made_with"]) > _MAX_COMMENT_CHARS:
                raise ValueError
            made_with = json.loads(row["made_with"])["any_vector"]
            distance, language = Distance(made_with["distance"]), made_with["language"]
        except (TypeError, KeyError, ValueError):
            raise ProviderError(NAME, None, "unsupported_collection") from None
        if row["typname"] not in ("vector", "halfvec") or not (language is None or language in LANGUAGES):
            raise ProviderError(NAME, None, "unsupported_collection")
        return _Table(
            sql=f"{quoted(self._address.schema)}.{quoted(name)}",
            name=name,
            type=self._extensions(session, row["typname"]),
            dimension=row["atttypmod"],
            distance=distance,
            language=language,
        )

    async def _create_collection(
        self,
        name: str,
        dimension: int,
        distance: Distance,
        keyword_language: str | None,
        indexed_keys: list[str],
    ) -> CollectionInfo:
        if keyword_language is not None and keyword_language not in LANGUAGES:
            raise ValueError("keyword_language is not one PostgreSQL has a text search configuration for")

        async def create(session: Session) -> CollectionInfo:
            await self._take_turns(session, name)
            try:
                table = await self._table(session, name)
            except NotFoundError:
                await self._make_table(session, name, dimension, distance, keyword_language)
                table = await self._table(session, name)
            if table.dimension != dimension:
                raise DimensionMismatchError(NAME, None, expected=table.dimension, actual=dimension)
            if table.distance != distance:
                raise DistanceMismatchError(NAME, expected=table.distance.value, actual=distance.value)
            if table.language != keyword_language:
                raise KeywordIndexError(
                    NAME, None, "keyword_language_mismatch", found=table.language, asked=keyword_language
                )
            await self._index_missing(session, table, indexed_keys)
            return await self._info(session, name, table)

        return await self._run(create)

    async def _take_turns(self, session: Session, name: str) -> None:
        """Held to the end of the transaction, so two callers creating one collection or its indexes take turns."""
        await session.rows(
            "SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))",
            f"any_vector:{self._address.schema}:{name}",
        )

    async def _make_table(
        self, session: Session, name: str, dimension: int, distance: Distance, language: str | None
    ) -> None:
        schema, table = quoted(self._address.schema), table_name(name)
        # CREATE SCHEMA IF NOT EXISTS asks for the right to create one even where it exists.
        if await session.row("SELECT 1 FROM pg_namespace WHERE nspname = $1", self._address.schema) is None:
            await session.rows("SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))", f"any_vector:{schema}")
            await session.run(f"CREATE SCHEMA IF NOT EXISTS {schema}")
        type = self._extensions(session, "vector" if dimension <= VECTOR_DIMENSIONS else "halfvec")
        made_with = json.dumps({"any_vector": {"distance": distance.value, "language": language}})
        await session.run(
            f"CREATE TABLE {schema}.{quoted(table)} ("
            f"id text CONSTRAINT {quoted(index_name(table, 'pkey'))} PRIMARY KEY, "
            "text text NOT NULL, metadata jsonb NOT NULL, "
            f"embedding {type}({dimension}) NOT NULL, "
            f"keywords tsvector GENERATED ALWAYS AS (to_tsvector('pg_catalog.{language or 'simple'}', text)) STORED); "
            f"CREATE INDEX {quoted(index_name(table, 'embedding'))} ON {schema}.{quoted(table)} "
            f"USING hnsw (embedding {type}_{_OPCLASSES[distance]}); "
            f"CREATE INDEX {quoted(index_name(table, 'keywords'))} ON {schema}.{quoted(table)} USING gin (keywords); "
            f"COMMENT ON TABLE {schema}.{quoted(table)} IS {_literal(made_with)}"
        )

    async def _missing(self, session: Session, table: _Table, keys: list[str]) -> dict[str, str]:
        """The keys with no index on this table, by the name the index would have."""
        wanted = {index_name(table.name, "metadata", key): key for key in keys}
        found = await session.rows(
            "SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "JOIN pg_class t ON t.oid = i.indrelid JOIN pg_namespace n ON n.oid = t.relnamespace "
            "WHERE n.nspname = $1 AND t.relname = $2 AND c.relname = ANY($3::text[])",
            self._address.schema,
            table.name,
            list(wanted),
        )
        for row in found:
            wanted.pop(row["relname"], None)
        return wanted

    async def _index_missing(self, session: Session, table: _Table, keys: list[str]) -> None:
        """Under ``_take_turns``. A name taken by anything but this table's index is an error, never passed over."""
        for name, key in (await self._missing(session, table, keys)).items():
            await session.run(f"CREATE INDEX {quoted(name)} ON {table.sql} ((metadata -> {_literal(key)}))")

    async def _ensure_indexes(self, name: str, keys: list[str]) -> None:
        async def ensure(session: Session) -> None:
            # Looked up first, so that a call with nothing to add waits for no other.
            if await self._missing(session, await self._table(session, name), keys):
                await self._take_turns(session, name)
                await self._index_missing(session, await self._table(session, name), keys)

        await self._run(ensure)

    @staticmethod
    async def _info(session: Session, name: str, table: _Table) -> CollectionInfo:
        count = (await session.row(f"SELECT count(*) AS count FROM {table.sql}"))["count"]
        return CollectionInfo(name=name, dimension=table.dimension, distance=table.distance, count=count)

    async def _describe_collection(self, name: str) -> CollectionInfo:
        async def describe(session: Session) -> CollectionInfo:
            return await self._info(session, name, await self._table(session, name))

        return await self._run(describe)

    async def _drop_collection(self, name: str) -> bool:
        async def drop(session: Session) -> bool:
            table = await self._table(session, name)
            await session.run(f"DROP TABLE {table.sql}")
            return True

        try:
            return await self._run(drop)
        except NotFoundError:
            return False

    async def _upsert(self, collection: str, points: list[Point]) -> None:
        ends = asyncio.get_running_loop().time() + self._timeout
        # All of them before the first is written.
        metadata = {}
        for point in points:
            _check_id(point.id)
            metadata[point.id] = _metadata(point)
            if len(f"{point.id}{storable(point.text)}{metadata[point.id]}".encode()) > MAX_POINT_BYTES:
                raise ValueError(f"the id, text and metadata of a point are together at most {MAX_POINT_BYTES} bytes")
            await asyncio.sleep(0)
        widths = {len(point.vector) for point in points}
        async for batch in _batches(points, metadata):

            async def write(session: Session, batch: list[_Row] = batch) -> None:
                table = await self._table(session, collection)
                for width in widths:
                    _check_dimension(table, width)
                # One statement for the batch, so that it ends when the call does.
                await session.rows(
                    f"INSERT INTO {table.sql} (id, text, metadata, embedding) "
                    f"SELECT id, text, metadata::jsonb, embedding::{table.type} "
                    "FROM unnest($1::text[], $2::text[], $3::text[], $4::text[]) "
                    "AS given(id, text, metadata, embedding) ON CONFLICT (id) DO UPDATE "
                    "SET text = EXCLUDED.text, metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding",
                    *(list(column) for column in zip(*batch, strict=True)),
                )

            await self._run(write, ends=ends)

    async def _fetch(self, collection: str, ids: list[str]) -> list[Record]:
        for id in ids:
            _check_id(id)

        async def fetch(session: Session) -> list[Record]:
            table = await self._table(session, collection)
            rows = await session.rows(
                "SELECT id, text, metadata::text AS metadata, embedding::text AS embedding "
                f"FROM {table.sql} WHERE id = ANY($1::text[])",
                ids,
            )
            asked, records = set(ids), {}
            del rows[len(asked) :]
            while rows:
                row = rows.pop()
                if len(row["embedding"]) > _MAX_VECTOR_CHARS:
                    raise ProviderError(NAME, None, "foreign_point")
                records[row["id"]] = _model(Record, row, vector=json.loads(row["embedding"]))
                await asyncio.sleep(0)
            return [records[id] for id in ids if id in records]

        return await self._run(fetch)

    async def _delete(self, collection: str, ids: list[str]) -> None:
        for id in ids:
            _check_id(id)

        async def delete(session: Session) -> None:
            table = await self._table(session, collection)
            await session.rows(f"DELETE FROM {table.sql} WHERE id = ANY($1::text[])", ids)

        await self._run(delete)

    async def _delete_where(self, collection: str, filter: Filter) -> None:
        async def delete(session: Session) -> None:
            table = await self._table(session, collection)
            where, values = _where(filter, first=1)
            await session.rows(f"DELETE FROM {table.sql}{where}", *values)

        await self._run(delete)

    async def _count(self, collection: str, filter: Filter | None) -> int:
        async def count(session: Session) -> int:
            table = await self._table(session, collection)
            where, values = _where(filter, first=1)
            found: int = (await session.row(f"SELECT count(*) AS count FROM {table.sql}{where}", *values))["count"]
            return found

        return await self._run(count)

    @staticmethod
    async def _nearest(
        session: Session, table: _Table, vector: list[float], limit: int, filter: Filter | None, columns: str
    ) -> list[Any]:
        where, values = _where(filter, first=2)
        statement = (
            f"SELECT {columns}, embedding {_OPERATORS[table.distance]} $1::text::{table.type} AS distance "
            f"FROM {table.sql}{where} ORDER BY embedding {_OPERATORS[table.distance]} $1::text::{table.type} "
            f"LIMIT {limit}"
        )
        # By default the index gives up after 40 rows, before the filter is applied to them.
        await session.run(
            f"SET LOCAL hnsw.iterative_scan = strict_order; "
            f"SET LOCAL hnsw.ef_search = {min(max(limit, _MIN_EF_SEARCH), _MAX_EF_SEARCH)}"
        )
        rows = await session.rows(statement, _literal_vector(vector), *values)
        if len(rows) < limit:
            # The scan also stops after hnsw.max_scan_tuples rows, so a short answer may not be the whole one. This
            # leaves the indexes on metadata in use.
            await session.run("SET LOCAL enable_indexscan = off")
            rows = await session.rows(statement, _literal_vector(vector), *values)
            await session.run("SET LOCAL enable_indexscan = on")
        return rows

    async def _search(self, collection: str, vector: list[float], limit: int, filter: Filter | None) -> list[Hit]:
        async def search(session: Session) -> list[Hit]:
            table = await self._table(session, collection)
            _check_dimension(table, len(vector))
            rows = await self._nearest(session, table, vector, limit, filter, "id, text, metadata::text AS metadata")
            return await _hits(rows, limit, lambda row: _similarity(table.distance, row["distance"]))

        return await self._run(search)

    @staticmethod
    async def _words(session: Session, table: _Table, query: str) -> str | None:
        """The query as a tsquery matching any of its words, or None when it has none.

        ``simple`` keeps every word, and PostgreSQL's ranking gives a word in every record the weight of a rare
        one, so English stop words are left out of the query unless there is nothing else in it.
        """
        row = await session.row(
            "WITH words AS (SELECT lexeme, $2::boolean AND cardinality("
            "ts_lexize('pg_catalog.english_stem', lexeme)) IS NOT DISTINCT FROM 0 AS stop "
            "FROM unnest(to_tsvector($1::text::regconfig, $3::text))) "
            "SELECT string_agg('''' || replace(replace(lexeme, chr(92), chr(92) || chr(92)), '''', '''''') || '''', "
            "' | ') AS query FROM words WHERE NOT stop OR NOT EXISTS (SELECT 1 FROM words WHERE NOT stop)",
            f"pg_catalog.{table.language or 'simple'}",
            table.language is None,
            storable(query),
        )
        words: str | None = row["query"]
        return words

    async def _matching(
        self, session: Session, table: _Table, query: str, limit: int, filter: Filter | None, columns: str
    ) -> list[Any]:
        words = await self._words(session, table, query)
        if words is None:
            return []
        where, values = _where(filter, "keywords @@ $1::text::tsquery", first=2)
        return await session.rows(
            f"SELECT {columns}, ts_rank(keywords, $1::text::tsquery) AS rank FROM {table.sql}{where} "
            f"ORDER BY rank DESC, id LIMIT {limit}",
            words,
            *values,
        )

    async def _keyword_search(self, collection: str, query: str, limit: int, filter: Filter | None) -> list[Hit]:
        async def search(session: Session) -> list[Hit]:
            table = await self._table(session, collection)
            rows = await self._matching(session, table, query, limit, filter, "id, text, metadata::text AS metadata")
            return await _hits(rows, limit, lambda row: row["rank"])

        return await self._run(search)

    async def _hybrid_search(
        self, collection: str, vector: list[float], query: str, limit: int, filter: Filter | None
    ) -> list[Hit]:
        candidates = max(limit * CANDIDATE_FACTOR, CANDIDATE_MIN)

        async def search(session: Session) -> list[Hit]:
            table = await self._table(session, collection)
            _check_dimension(table, len(vector))
            scores: dict[str, float] = {}
            for rows in (
                await self._nearest(session, table, vector, candidates, filter, "id"),
                await self._matching(session, table, query, candidates, filter, "id"),
            ):
                for rank, row in enumerate(rows[:candidates]):
                    scores[row["id"]] = scores.get(row["id"], 0.0) + 1.0 / (rank + 2)
            best = sorted(scores, key=lambda id: scores[id], reverse=True)[:limit]
            # Filtered again: a point can have been written since it was ranked.
            where, values = _where(filter, "id = ANY($1::text[])", first=2)
            rows = await session.rows(
                f"SELECT id, text, metadata::text AS metadata FROM {table.sql}{where}", best, *values
            )
            order = {id: place for place, id in enumerate(best)}
            rows = sorted((row for row in rows if row["id"] in order), key=lambda row: order[row["id"]])
            return await _hits(rows, limit, lambda row: scores[row["id"]])

        return await self._run(search)


async def _hits(rows: list[Any], limit: int, score: Callable[[Any], float]) -> list[Hit]:
    """The first ``limit``, emptying ``rows`` so that no row is held beside its hit."""
    del rows[limit:]
    rows.reverse()
    hits = []
    while rows:
        row = rows.pop()
        hits.append(_model(Hit, row, score=score(row)))
        del row
        # Other calls get their turn between two rows.
        await asyncio.sleep(0)
    return hits


async def _batches(points: list[Point], metadata: dict[str, str]) -> AsyncIterator[list[_Row]]:
    """The points as rows, the last of an id standing for it, in batches of bounded length."""
    batch: list[_Row] = []
    size = 0
    for point in {point.id: point for point in points}.values():
        text = storable(point.text)
        row = (point.id, text, metadata[point.id], _literal_vector(point.vector))
        length = len(text.encode()) + len(row[2].encode()) + len(row[3])
        if batch and (len(batch) == UPSERT_BATCH or size + length > _BATCH_BYTES):
            yield batch
            batch, size = [], 0
        batch.append(row)
        size += length
        await asyncio.sleep(0)
    if batch:
        yield batch


def _check_id(id: str) -> None:
    if storable(id) != id:
        raise ValueError("PostgreSQL takes no id with a NUL character or half a surrogate pair")


def _metadata(point: Point) -> str:
    if len(point.metadata) > MAX_METADATA_KEYS:
        raise ValueError(f"the metadata of a point has at most {MAX_METADATA_KEYS} keys")
    return "{" + ", ".join(f"{json.dumps(key)}: {_value(value)}" for key, value in point.metadata.items()) + "}"


def _value(value: str | int | float | bool) -> str:
    """As ``jsonb`` gives it back, so that its length is known and 1e300 is still a float: with every digit."""
    if isinstance(value, str):
        return json.dumps(storable(value), ensure_ascii=False)
    if not isinstance(value, float):
        return json.dumps(value)
    digits = format(Decimal(repr(value)), "f")
    return digits if "." in digits else f"{digits}.0"


def _check_dimension(table: _Table, width: int) -> None:
    if width != table.dimension:
        raise DimensionMismatchError(NAME, None, expected=table.dimension, actual=width)


def _similarity(distance: Distance, found: float) -> float:
    if math.isnan(found):
        # Cosine has no answer for a vector of zeros, which PostgreSQL sorts after every other.
        return -1.0
    if distance is Distance.EUCLIDEAN:
        return 1.0 / (1.0 + found)
    return -found if distance is Distance.DOT else 1.0 - found


def _model[M: (Hit, Record)](model: type[M], row: Any, **fields: Any) -> M:
    if len(row["metadata"] or "") > MAX_POINT_BYTES:
        raise ProviderError(NAME, None, "foreign_point")
    try:
        metadata = json.loads(row["metadata"])
        if len(metadata) > MAX_METADATA_KEYS:
            raise ValueError
        return model(id=row["id"], text=row["text"], metadata=metadata, **fields)
    except (ValidationError, ValueError, TypeError):
        raise ProviderError(NAME, None, "foreign_point") from None

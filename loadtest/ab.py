"""Compare two builds of Otari on one machine: measure each, then analyze.

``./run.sh BASE HEAD`` drives it, swapping the image under test between calls:

    uv run ab.py prepare    --dir D     # records the plan, prints the turn order
    uv run ab.py seed       --dir D --variant base|head
    uv run ab.py turn       --dir D --variant base|head --turn N
    uv run ab.py statements --dir D --variant base|head
    uv run ab.py warm                   # one request on a fresh replica, touching no usage rows
    uv run ab.py cold-reads             # prints the reads timed cold
    uv run ab.py cold       --dir D --variant base|head --read NAME --rep N

``comparison.py`` then calls ``analyze``, which writes ``perf.json`` and
``report.md`` and returns what the checks read. The method is in README.md.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx
import psycopg
import redis

GATEWAY = "http://otari:8000"
MASTER_KEY = "loadtest-master-key"
VARIANTS = ("base", "head")
ROUNDS = 4  # turns per build, alternating base head head base ...
# Per route per turn. A turn's p50 from 100 requests is already several times
# steadier than the spread between turns, so the turns carry the signal.
SECONDS = 6
RPM = 1000
# The fake provider's fixed timing (docker-compose.yml), subtracted from the client's.
LATENCY_MS = int(os.environ["FAKE_LATENCY_MS"])
TTFT_MS = int(os.environ["FAKE_TTFT_MS"])
DIRECT = "togethersim:llama-3.3-70b"  # Model 2, no policy
MODEL1 = "vertexsim:gemini-2.5-flash"
# Smallest change reported: identical builds' turns have differed by up to 6% at p50.
MIN_EFFECT_MS, MIN_EFFECT_PCT = 1.0, 10.0
MIN_STATEMENT_INCREASE = 0.5
TRANSACTION_CONTROL = {"BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE"}
# PostgreSQL's own foreign-key checks, which it runs once per row written. A background
# write's own statement runs once and a call floor excludes it, but its per-row checks
# clear that floor, so they are excluded by shape instead.
FOREIGN_KEY_CHECKS = ("SELECT $_ FROM ONLY%", "SELECT 1 FROM ONLY%")


@dataclass(frozen=True)
class Scenario:
    """A route or hot path: what each request asks for, and on which tenant."""

    model: str = DIRECT
    stream: bool = False
    pooled: bool = False  # the key has a shared budget every request debits
    fill_model1: bool = False  # Model 1's minute used up first, so the policy spills


SCENARIOS = {
    "direct": Scenario(),
    "pooled": Scenario(pooled=True),
    "spill": Scenario(model="summarize", fill_model1=True),
    "stream": Scenario(stream=True),
}


@dataclass(frozen=True)
class Read:
    """A dashboard read whose cost grows with an organization's usage rows.

    ``path`` may name ``{model}``, the catalog id of the seeded model, which only a
    running build can say.
    """

    path: str
    params: tuple[tuple[str, str], ...] = ()
    cold: bool = False  # also timed with every cache dropped


READS = {
    "catalog-model": Read("/api/v1/catalog/models/{model}", cold=True),
    "catalog-model-speed": Read("/api/v1/catalog/models/{model}", (("include_speed", "true"),)),
    "catalog-list": Read("/api/v1/catalog/models"),
    # Home's spend summary: these four breakdowns, as the dashboard asks for them.
    "usage-summary": Read(
        "/api/v1/usage/summary",
        (("dimensions", "user"), ("dimensions", "api_key"), ("dimensions", "model"), ("dimensions", "provider")),
        cold=True,
    ),
    "usage-tool": Read("/api/v1/usage/summary", (("dimensions", "tool"), ("tool", "code_execution"))),
    "fallbacks": Read("/api/v1/organizations/me/automatic-fallbacks", cold=True),
}
ROUTES = [*SCENARIOS, *READS]
# Requests per read per turn, sent one at a time: a read takes hundreds of
# milliseconds at this volume, so load would only measure a queue. Their median
# outlasts one slow request, and the turns carry the signal.
READ_REPEATS = 3
# The busy organization the reads aggregate over: about what the busiest one on
# otari.ai sends in 30 days, so a read costs here what it costs there.
SEED_ROWS = 400_000
SEED_DAYS = 30
SEED_MODEL = "llama-3.3-70b"
SEED_WORKERS = 2  # inserting in parallel, one per Postgres core
# Smallest change in buffer pages per read reported.
MIN_PAGES, MIN_PAGES_PCT = 100, 10.0


# The stack


def dsn(db: str) -> str:
    return f"postgresql://otari:otari@postgres:5432/{db}"


def cpu_seconds() -> float:
    text = httpx.get(f"{GATEWAY}/metrics", timeout=10).text
    return float(re.search(r"^process_cpu_seconds_total\s+(\S+)", text, re.MULTILINE).group(1))


@dataclass
class Tenant:
    """A service user and its service key, with a per-end-user budget, and optionally a
    shared pool: a scoped budget on the key, one row every end user debits."""

    service_user: str
    key: str
    key_id: str


def create_tenant(name: str, pooled: bool) -> Tenant:
    with httpx.Client(
        base_url=f"{GATEWAY}/api/v1", headers={"Authorization": f"Bearer {MASTER_KEY}"}, timeout=30
    ) as client:

        def post(path: str, payload: dict) -> dict:
            response = client.post(path, json=payload)
            if response.is_error:
                raise RuntimeError(f"POST {path} -> {response.status_code}: {response.text[:500]}")
            return response.json()

        service_user = f"loadtest-{name}-{random.getrandbits(32):08x}"
        end_user_budget = post("/budgets", {"name": f"{name} end user", "max_budget": 100, "budget_duration_sec": 3600})
        post("/users", {"user_id": service_user})
        key = post(
            "/keys",
            {
                "key_name": name,
                "user_id": service_user,
                "is_service_key": True,
                "end_user_budget_id": end_user_budget["budget_id"],
            },
        )
        if pooled:
            pool = post("/budgets", {"name": f"{name} pool", "max_budget": 10_000, "budget_duration_sec": 86_400})
            post(
                "/scoped-budgets",
                {"scope_type": "api_token", "scope_id": key["id"], "budget_id": pool["budget_id"], "name": name},
            )
    return Tenant(service_user, key["key"], key["id"])


def wait_for_drain(tenant: Tenant, db: str, timeout: float = 30) -> None:
    """Wait until none of the tenant's budget reservations is still active.

    Raises on timeout: statements counted with requests still in flight would
    undercount this build and read as a change between the two.
    """
    deadline = time.time() + timeout
    with psycopg.connect(dsn(db), autocommit=True) as conn:
        while time.time() < deadline:
            active = conn.execute(
                "SELECT COUNT(*) FROM budget_reservations r JOIN users u ON u.user_id = r.user_id "
                "WHERE u.parent_user_id = %s AND r.status = 'active'",
                (tenant.service_user,),
            ).fetchone()[0]
            if not active:
                return
            time.sleep(1)
    raise TimeoutError(f"{active} budget reservations still active after {timeout:.0f}s")


# Load


@dataclass
class Result:
    status: int  # 0 when the connection failed
    latency_ms: float
    ttft_ms: float | None = None
    served_by: str | None = None  # the fake provider slot that answered
    complete: bool = True  # a stream ended in [DONE]


async def _one(client: httpx.AsyncClient, scenario: Scenario, prompt: str, users: int) -> Result:
    body = {
        "model": scenario.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256,
        "stream": scenario.stream,
        "user": f"enduser-{random.randrange(users):05d}",
    }
    started = time.perf_counter()

    def elapsed() -> float:
        return (time.perf_counter() - started) * 1000

    try:
        if not scenario.stream:
            response = await client.post("/api/v1/chat/completions", json=body)
            if response.status_code != 200:
                return Result(response.status_code, elapsed())
            content = response.json()["choices"][0]["message"]["content"] or ""
            return Result(200, elapsed(), served_by=content.split("served-by:")[-1][:2])
        async with client.stream("POST", "/api/v1/chat/completions", json=body) as response:
            result = Result(response.status_code, 0.0, complete=False)
            async for line in response.aiter_lines():
                if line == "data: [DONE]":
                    result.complete = True
                elif line.startswith("data: ") and "served-by:" in line and result.ttft_ms is None:
                    result.ttft_ms = elapsed()
                    result.served_by = line.split("served-by:")[-1][:2]
            result.latency_ms = elapsed()
            return result
    # Anything else (a body that is not the JSON it should be) is recorded too:
    # raised, it would surface in gather() and lose the whole run's results.
    except Exception:  # noqa: BLE001
        return Result(0, elapsed(), complete=False)


async def _run(key: str, scenario: Scenario, rpm: int, seconds: float, users: int) -> list[Result]:
    """Open loop: requests go out on schedule whatever the gateway's latency, so a
    slow gateway builds a queue rather than slowing the test down."""
    prompt = " ".join(["the quick brown fox jumps over the lazy dog"] * 45)  # about 500 tokens
    limits = httpx.Limits(max_connections=1000, max_keepalive_connections=1000)
    headers = {"Authorization": f"Bearer {key}"}
    async with httpx.AsyncClient(base_url=GATEWAY, headers=headers, timeout=120, limits=limits) as client:
        begin, tasks = time.perf_counter(), []
        for index in range(int(rpm * seconds / 60)):
            await asyncio.sleep(max(0.0, begin + index * 60 / rpm - time.perf_counter()))
            tasks.append(asyncio.create_task(_one(client, scenario, prompt, users)))
        return await asyncio.gather(*tasks)


def send(key: str, scenario: Scenario, rpm: int = RPM, seconds: float = SECONDS, users: int = 200) -> list[Result]:
    return asyncio.run(_run(key, scenario, rpm, seconds, users))


# Measuring


def save(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def prepare(directory: Path) -> None:
    """Record the plan, and print the order the builds take turns in."""
    save(
        directory / "meta.json",
        {
            variant: {"ref": os.environ.get(f"{variant.upper()}_REF"), "id": os.environ.get(f"{variant.upper()}_ID")}
            for variant in VARIANTS
        }
        | {
            "config": {
                "rounds": ROUNDS,
                "scenarios": ROUTES,
                "seconds": SECONDS,
                "rpm": RPM,
                "read_repeats": READ_REPEATS,
                "seed_rows": SEED_ROWS,
            }
        },
    )
    # base head head base ...: drift in the machine's speed over the run lands on both.
    print(" ".join(VARIANTS[:: 1 if r % 2 == 0 else -1][i] for r in range(ROUNDS) for i in range(2)))


def _tenants(directory: Path, variant: str) -> dict[bool, Tenant]:
    """The build's two tenants, without and with a shared pool, made on its first turn."""
    path = directory / f"tenants-{variant}.json"
    if not path.exists():
        save(path, {str(pooled): asdict(create_tenant(f"ab-{variant}", pooled)) for pooled in (False, True)})
    return {pooled == "True": Tenant(**fields) for pooled, fields in json.loads(path.read_text()).items()}


def turn(directory: Path, variant: str, number: int) -> None:
    """One build's turn on a freshly started replica: every scenario once."""
    tenants = _tenants(directory, variant)
    store = redis.Redis(host="redis")
    send(tenants[False].key, SCENARIOS["direct"], seconds=5)  # discarded: a fresh process's warm-up
    for name, scenario in SCENARIOS.items():
        store.flushdb()  # rate-limit windows start empty, so every turn sees Model 1's cap the same
        tenant = tenants[scenario.pooled]
        if scenario.fill_model1:
            send(tenant.key, Scenario(model=MODEL1), rpm=6000, seconds=1)  # its 100 requests, in a burst
        before = cpu_seconds()
        results = send(tenant.key, scenario)
        cpu = cpu_seconds() - before
        served = [r for r in results if r.status == 200 and r.complete]
        # The gateway's overhead: the client's latency minus the fake's (its time to
        # first token when streamed), on Model 2 only, since a spill run's requests
        # that did not spill measure something else.
        if scenario.stream:
            samples = [r.ttft_ms - TTFT_MS for r in served if r.served_by == "m2" and r.ttft_ms]
        else:
            samples = [r.latency_ms - LATENCY_MS for r in served if r.served_by == "m2"]
        label = f"{number:02d}-{variant}-{name}"
        save(
            directory / "runs" / f"{label}.json",
            {
                "label": label,
                "turn": number,
                "variant": variant,
                "scenario": name,
                "samples": [round(s, 2) for s in samples],
                "errors": len(results) - len(served),
                "cpu_ms_per_request": cpu * 1000 / len(served) if served else None,
            },
        )
        print(f"{label}: {len(samples)} samples, p50 {statistics.median(samples) if samples else 'n/a'}")
    _seed(directory, variant, tenants[False])
    paths = _read_paths(directory, variant)
    with _reader() as client:
        _get(client, paths[next(iter(READS))])  # discarded: the first read pays for the catalog build
        for name in READS:
            before = cpu_seconds()
            results = [_get(client, paths[name]) for _ in range(READ_REPEATS)]
            cpu = cpu_seconds() - before
            served = [r for r in results if r.status == 200]
            label = f"{number:02d}-{variant}-{name}"
            save(
                directory / "runs" / f"{label}.json",
                {
                    "label": label,
                    "turn": number,
                    "variant": variant,
                    "scenario": name,
                    "samples": [round(r.latency_ms, 2) for r in served],
                    "errors": len(results) - len(served),
                    "cpu_ms_per_request": cpu * 1000 / len(served) if served else None,
                },
            )
            p50 = statistics.median(r.latency_ms for r in served) if served else "n/a"
            print(f"{label}: {len(served)} samples, p50 {p50}")


# Reads


def _seed(directory: Path, variant: str, tenant: Tenant) -> None:
    """Give the tenant's organization a month of busy traffic, once per build.

    Written straight to ``usage_logs`` in the tenant's workspace, in columns both
    builds have. Mostly the seeded model on one provider, as a popular model's
    traffic is, with the wide JSON columns about as full as served rows carry them,
    so a page holds as few rows as it does in production. Vacuumed afterwards, as
    autovacuum would have done to rows that old, so the visibility map is set.
    """
    marker = directory / f"seeded-{variant}"
    if marker.exists():
        return
    started = time.perf_counter()
    chunk = -(-SEED_ROWS // SEED_WORKERS)
    ranges = [(first, min(first + chunk - 1, SEED_ROWS)) for first in range(1, SEED_ROWS + 1, chunk)]
    with ThreadPoolExecutor(len(ranges)) as pool:
        list(pool.map(lambda r: _insert_usage(variant, tenant, *r), ranges))
    with psycopg.connect(dsn(f"ab_{variant}")) as conn:
        # Written past the hourly rollup, into hours its worker may already have built; hold the
        # worker's lock so deleting cells and coverage cannot interleave with a refresh pass.
        if conn.execute("SELECT to_regclass('usage_hourly')").fetchone()[0] is not None:
            conn.execute("SELECT pg_advisory_xact_lock(7394211603)")
            conn.execute("DELETE FROM usage_hourly")
            conn.execute("DELETE FROM usage_hourly_coverage")
    with psycopg.connect(dsn(f"ab_{variant}"), autocommit=True) as conn:
        conn.execute("VACUUM ANALYZE usage_logs")
        size = conn.execute("SELECT pg_size_pretty(pg_total_relation_size('usage_logs'))").fetchone()[0]
    marker.touch()
    print(f"{variant}: seeded {SEED_ROWS} usage rows ({size}) in {time.perf_counter() - started:.0f}s")


def _insert_usage(variant: str, tenant: Tenant, first: int, last: int) -> None:
    """Seed rows ``first`` to ``last``; each row's values follow from its number."""
    with psycopg.connect(dsn(f"ab_{variant}"), autocommit=True) as conn:
        conn.execute(
            """
            INSERT INTO usage_logs (
                id, workspace_id, api_key_id, timestamp, model, provider, endpoint, status, source,
                counts_toward_budget, deployment_paid, attempt_position, attempt_count,
                prompt_tokens, completion_tokens, total_tokens, cache_read_tokens, cost,
                latency_ms, ttft_ms, billing_meters, pricing_breakdown, routing_plan
            )
            SELECT
                gen_random_uuid()::text, k.workspace_id, k.id,
                now() - make_interval(secs => random() * %(days)s * 86400),
                CASE WHEN n %% 10 < 7 THEN %(model)s WHEN n %% 10 < 9 THEN 'gemini-2.5-flash' ELSE 'mistral-small' END,
                CASE WHEN n %% 10 < 7 THEN 'togethersim' WHEN n %% 10 < 9 THEN 'vertexsim' ELSE 'mistralsim' END,
                '/v1/chat/completions',
                CASE WHEN n %% 20 = 0 THEN 'error' ELSE 'success' END,
                'gateway', true, false,
                CASE WHEN n %% 25 = 0 THEN 2 ELSE 1 END, CASE WHEN n %% 25 = 0 THEN 2 ELSE 1 END,
                1000 + n %% 4000, 50 + n %% 500, 1050 + n %% 4000 + n %% 500, (n %% 3) * 300,
                0.0001 + (n %% 100) * 0.00001,
                400 + n %% 3000, CASE WHEN n %% 2 = 0 THEN 80 + n %% 900 END,
                CASE WHEN n %% 1000 = 1 THEN json_build_object(
                    'total_input_tokens', 1000 + n %% 4000,
                    'tools', '{"code_execution":{"billed":1,"errors":0}}'::json) END,
                json_build_array(
                    json_build_object('meter', 'input', 'units', 1000 + n %% 4000, 'rate_per_million', 0.88,
                                      'cost', 0.00088),
                    json_build_object('meter', 'output', 'units', 50 + n %% 500, 'rate_per_million', 0.88,
                                      'cost', 0.00044),
                    json_build_object('meter', 'cache_read', 'units', (n %% 3) * 300, 'rate_per_million', 0.088,
                                      'cost', 0.0)),
                CASE WHEN n %% 3 = 0 THEN json_build_object(
                    'policy', 'summarize', 'router', 'priority',
                    'candidates', json_build_array('vertexsim:gemini-2.5-flash', 'togethersim:llama-3.3-70b'),
                    'note', repeat('x', 120)) END
            FROM generate_series(%(first)s::int, %(last)s::int) AS n,
                (SELECT id, workspace_id FROM api_keys WHERE id = %(key)s) AS k
            """,
            {"days": SEED_DAYS, "model": SEED_MODEL, "first": first, "last": last, "key": tenant.key_id},
        )


def _read_paths(directory: Path, variant: str) -> dict[str, str]:
    """Each read's path and query, with the seeded model's catalog id filled in."""
    path = directory / f"reads-{variant}.json"
    if not path.exists():
        with _reader() as client:
            response = client.get("/api/v1/catalog/models", params={"search": SEED_MODEL})
            response.raise_for_status()
            model = response.json()["models"][0]["id"]
        save(
            path,
            {
                name: httpx.URL(read.path.format(model=model), params=read.params).raw_path.decode()
                for name, read in READS.items()
            },
        )
    return json.loads(path.read_text())


def _reader() -> httpx.Client:
    """The deployment's master key: the reads cover the organization its default workspace is in."""
    return httpx.Client(base_url=GATEWAY, headers={"Authorization": f"Bearer {MASTER_KEY}"}, timeout=300)


def _get(client: httpx.Client, path: str) -> Result:
    started = time.perf_counter()
    try:
        status = client.get(path).status_code
    except httpx.HTTPError:
        status = 0
    return Result(status, (time.perf_counter() - started) * 1000)


def _pages(variant: str, paths: dict[str, str], repeats: int = 3) -> dict[str, dict[str, int]]:
    """Buffer pages per read, from ``pg_stat_statements``.

    A page is 8 KB read from Postgres' cache or, past it, from disk, so the count
    is what the read costs cold, whatever this machine had cached: unlike its
    latency, it does not move between runs. A statement run less than once a read
    is background work (the reservation sweeper, a usage flush) and is left out. A
    foreign-key check is left out by its shape instead, because a background write
    runs one per row written and so clears that floor. Statements are not counted:
    the selector index rebuilds every minute, and a rebuild inside a read's window
    adds dozens of them but almost no pages. A read with any request that failed is
    left uncounted rather than counted as the nothing it read, which would pass as
    an improvement.
    """
    db = f"ab_{variant}"
    counted: dict[str, dict[str, int]] = {}
    with _reader() as client:
        for name, path in paths.items():
            if _get(client, path).status != 200:
                print(f"{variant} {name}: failed, pages not counted")
                continue
            with psycopg.connect(dsn("otari"), autocommit=True) as conn:
                conn.execute("SELECT pg_stat_statements_reset()")
            if any(_get(client, path).status != 200 for _ in range(repeats)):
                print(f"{variant} {name}: failed, pages not counted")
                continue
            with psycopg.connect(dsn("otari")) as conn:
                (pages,) = conn.execute(
                    """
                    SELECT COALESCE(SUM(shared_blks_hit + shared_blks_read), 0)
                    FROM pg_stat_statements
                    WHERE dbid = (SELECT oid FROM pg_database WHERE datname = %s)
                      AND query NOT LIKE '%%pg_stat%%'
                      AND upper(split_part(ltrim(query), ' ', 1)) <> ALL(%s)
                      AND query NOT LIKE ALL(%s)
                      AND calls >= %s
                    """,
                    (db, sorted(TRANSACTION_CONTROL), list(FOREIGN_KEY_CHECKS), repeats),
                ).fetchone()
            counted[name] = {"pages": round(int(pages) / repeats)}
            print(f"{variant} {name}: {counted[name]['pages']} pages per read")
    return counted


def warm() -> None:
    """Pay a fresh replica's first catalog build before any read is timed cold."""
    with _reader() as client:
        client.get("/api/v1/catalog/models").raise_for_status()


def cold(directory: Path, variant: str, name: str, rep: int) -> None:
    """One read on a database whose every cache run.sh has just dropped."""
    path = _read_paths(directory, variant)[name]
    with _reader() as client:
        result = _get(client, path)
    save(
        directory / "cold" / f"{variant}-{name}-{rep}.json",
        {"variant": variant, "read": name, "latency_ms": round(result.latency_ms, 1), "status": result.status},
    )
    print(f"cold {variant} {name} #{rep}: {result.latency_ms:.0f} ms ({result.status})")


def statements(directory: Path, variant: str) -> None:
    """Statements per request over 100 identical requests on end users that already
    exist, straight to Model 2 and spilled past a full Model 1; then each read's
    buffer pages. Run on the replica of the build's last turn."""
    tenant, db = _tenants(directory, variant)[False], f"ab_{variant}"
    store = redis.Redis(host="redis")
    for mode, scenario in (("direct", SCENARIOS["direct"]), ("spill", SCENARIOS["spill"])):
        store.flushdb()
        send(tenant.key, scenario, rpm=1200, seconds=6, users=50)  # creates the end users, fills Model 1
        wait_for_drain(tenant, db)
        with psycopg.connect(dsn("otari"), autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS pg_stat_statements")
            conn.execute("SELECT pg_stat_statements_reset()")
        send(tenant.key, scenario, rpm=1200, seconds=5, users=50)  # 100 requests
        wait_for_drain(tenant, db)
        with psycopg.connect(dsn("otari")) as conn:
            # Left out: PostgreSQL's own foreign-key checks, the drain wait's query,
            # and anything run less than once every other request.
            rows = conn.execute(
                """
                SELECT calls, regexp_replace(query, '\\s+', ' ', 'g')
                FROM pg_stat_statements
                WHERE dbid = (SELECT oid FROM pg_database WHERE datname = %s)
                  AND query NOT LIKE '%%pg_stat%%' AND query NOT LIKE '%%budget_reservations r JOIN users%%'
                  AND query NOT LIKE ALL(%s)
                  AND calls >= 50
                ORDER BY calls DESC
                """,
                (db, list(FOREIGN_KEY_CHECKS)),
            ).fetchall()
        counted = [(round(calls / 100, 2), query) for calls, query in rows]
        save(directory / f"statements-{variant}-{mode}.json", counted)
        print(f"{variant} {mode}: {sum(n for n, _ in counted):.1f} statements per request")
    save(directory / f"pages-{variant}.json", _pages(variant, _read_paths(directory, variant)))


# Analysis


def _r(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def _latency(runs: list[dict], scenario: str) -> dict | None:
    """Judge a route by each build's per-turn p50s.

    A regression only when every head turn is slower than every base turn by more
    than the smallest change reported, an improvement in the mirror case, and
    unchanged otherwise. Something else loading the machine during a turn can only
    blur the two apart, never make them separate, unless it hits every turn of one
    build and none of the other's, which the alternating order makes unlikely.
    """
    group = sorted((r for r in runs if r["scenario"] == scenario and r["samples"]), key=lambda r: r["turn"])
    p50s = {v: [statistics.median(r["samples"]) for r in group if r["variant"] == v] for v in VARIANTS}
    if not all(p50s.values()):
        return None
    base, head = statistics.median(p50s["base"]), statistics.median(p50s["head"])
    threshold = max(MIN_EFFECT_MS, min(p50s["base"]) * MIN_EFFECT_PCT / 100)
    if min(p50s["head"]) - max(p50s["base"]) > threshold:
        verdict = "regression"
    elif min(p50s["base"]) - max(p50s["head"]) > threshold:
        verdict = "improvement"
    else:
        verdict = "unchanged"
    cpu = {}
    for v in VARIANTS:
        measured = [r["cpu_ms_per_request"] for r in group if r["variant"] == v and r["cpu_ms_per_request"]]
        cpu[v] = statistics.median(measured) if measured else None
    return {
        "p50": {
            "base": _r(base),
            "head": _r(head),
            "delta": _r(head - base),
            "delta_pct": _r((head - base) / base * 100, 1),
        },
        "turn_p50s": {v: [_r(p) for p in p50s[v]] for v in VARIANTS},
        "threshold": _r(threshold),
        "verdict": verdict,
        "cpu_ms_per_request": {v: _r(cpu[v], 3) for v in VARIANTS},
    }


def _statements(directory: Path, mode: str) -> dict | None:
    paths = {v: directory / f"statements-{v}-{mode}.json" for v in VARIANTS}
    if not all(path.exists() for path in paths.values()):
        return None
    per_query: dict[str, dict[str, float]] = {v: {} for v in VARIANTS}
    for v in VARIANTS:
        for n, query in json.loads(paths[v].read_text()):
            per_query[v][query] = per_query[v].get(query, 0) + n
    changed = [
        {
            "query": f"{query[:110]}…" if len(query) > 110 else query,
            "base": round(per_query["base"].get(query, 0)),
            "head": round(per_query["head"].get(query, 0)),
        }
        for query in sorted(set(per_query["base"]) | set(per_query["head"]))
        if round(per_query["base"].get(query, 0)) != round(per_query["head"].get(query, 0))
    ]
    # Judged on data statements only: background transactions (the reservation
    # sweeper, usage-log flushes) land in the count as fractions of a BEGIN, COMMIT
    # or ROLLBACK, and on identical builds have moved BEGIN across a rounding line.
    data = {
        v: [n for q, n in per_query[v].items() if q.split(" ", 1)[0].upper() not in TRANSACTION_CONTROL]
        for v in VARIANTS
    }
    whole = sum(round(n) for n in data["head"]) - sum(round(n) for n in data["base"])
    raw = sum(data["head"]) - sum(data["base"])
    if whole >= 1 and raw >= MIN_STATEMENT_INCREASE:
        verdict = "regression"
    elif whole <= -1 and raw <= -MIN_STATEMENT_INCREASE:
        verdict = "improvement"
    else:
        verdict = "unchanged"
    return {
        "base": _r(sum(data["base"])),
        "head": _r(sum(data["head"])),
        "delta": _r(raw),
        "changed": changed,
        "verdict": verdict,
    }


def _read_pages(directory: Path) -> dict[str, dict] | None:
    """Judge each read by the buffer pages it touches, which is what it costs cold.

    A regression when head touches more than the larger of ``MIN_PAGES`` and
    ``MIN_PAGES_PCT`` of base, an improvement in the mirror case.
    """
    paths = {v: directory / f"pages-{v}.json" for v in VARIANTS}
    if not all(path.exists() for path in paths.values()):
        return None
    counted = {v: json.loads(paths[v].read_text()) for v in VARIANTS}
    judged = {}
    for name in READS:
        base, head = counted["base"].get(name), counted["head"].get(name)
        if base is None or head is None:
            judged[name] = None
            continue
        threshold = max(MIN_PAGES, base["pages"] * MIN_PAGES_PCT / 100)
        delta = head["pages"] - base["pages"]
        verdict = "regression" if delta > threshold else "improvement" if -delta > threshold else "unchanged"
        judged[name] = {"base": base, "head": head, "delta": delta, "verdict": verdict}
    return judged


def _cold(directory: Path) -> dict[str, dict]:
    """Each cold-timed read's median latency per build. Reported, not judged: a cold
    read's time is the machine's disk, which varies between CI runners."""
    samples = [json.loads(path.read_text()) for path in sorted((directory / "cold").glob("*.json"))]
    cold = {}
    for name in (n for n, read in READS.items() if read.cold):
        per = {
            v: [s["latency_ms"] for s in samples if s["read"] == name and s["variant"] == v and s["status"] == 200]
            for v in VARIANTS
        }
        cold[name] = {v: _r(statistics.median(per[v]), 0) if per[v] else None for v in VARIANTS}
    return cold


def analyze(directory: Path) -> dict:
    """Read a run's results; write perf.json and report.md; return the figures."""
    meta = json.loads((directory / "meta.json").read_text())
    runs = [json.loads(path.read_text()) for path in sorted((directory / "runs").glob("*.json"))]
    plan = meta["config"]
    missing = []
    for scenario in plan["scenarios"]:
        usable = {
            v: sum(1 for r in runs if (r["scenario"], r["variant"]) == (scenario, v) and r["samples"]) for v in VARIANTS
        }
        if any(n != plan["rounds"] for n in usable.values()):
            missing.append(f"{scenario}: base ran {usable['base']} of {plan['rounds']}, head {usable['head']}")
    perf = {
        **meta,
        "scenarios": {s: _latency(runs, s) for s in plan["scenarios"]},
        "statements": {mode: _statements(directory, mode) for mode in ("direct", "spill")},
        "pages": _read_pages(directory),
        "cold": _cold(directory),
        # From every head run, not the compared ones: a run that served nothing has
        # no samples and drops out of the comparison, but its failures still count.
        "head_errors": sum(r["errors"] for r in runs if r["variant"] == "head"),
        "missing_runs": missing,
    }
    (directory / "perf.json").write_text(json.dumps(perf, indent=2))
    (directory / "report.md").write_text(render(perf))
    return perf


MARK = {"regression": "🔴 regression", "improvement": "🟢 improvement", "unchanged": "unchanged"}


def render(perf: dict) -> str:
    lines = [
        "## Load test, base vs head",
        "",
        f"base `{perf['base']['ref']}`, head `{perf['head']['ref']}`",
        "",
        "Gateway overhead in ms at 1,000 requests a minute: the client's latency minus the fake provider's "
        "(time to first token when streamed), as the median of each build's per-turn p50s. A dashboard read "
        f"({', '.join(READS)}) is instead its whole latency, {READ_REPEATS} at a time one after another, over "
        f"an organization seeded with {SEED_ROWS:,} usage rows. A route regressed "
        "or improved only when every turn of one build is beyond every turn of the other by more than "
        f"max({MIN_EFFECT_MS} ms, {MIN_EFFECT_PCT}% of base).",
        "",
        "| route | p50 base | p50 head | change | base turns | head turns | verdict |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for name, cell in perf["scenarios"].items():
        if cell is None:
            lines.append(f"| {name} | | | | | | no runs to compare |")
            continue
        p50, turns = cell["p50"], cell["turn_p50s"]
        lines.append(
            f"| {name} | {p50['base']:.1f} | {p50['head']:.1f} | {p50['delta']:+.1f} ({p50['delta_pct']:+.0f}%) "
            f"| {', '.join(f'{t:.1f}' for t in turns['base'])} | {', '.join(f'{t:.1f}' for t in turns['head'])} "
            f"| {MARK[cell['verdict']]} |"
        )
    lines += ["", "| data statements per request | base | head | change | verdict |", "|---|---:|---:|---:|---|"]
    for mode, s in perf["statements"].items():
        if s is None:
            lines.append(f"| {mode} | | | | not counted |")
            continue
        lines.append(f"| {mode} | {s['base']:.1f} | {s['head']:.1f} | {s['delta']:+.1f} | {MARK[s['verdict']]} |")
    lines += [
        "",
        "Buffer pages (8 KB) each read touches, cached or from disk: what it costs with a cold cache, which "
        "warm latency on this machine cannot show. Judged at "
        f"max({MIN_PAGES} pages, {MIN_PAGES_PCT}% of base). Cold is one read's latency after every cache was "
        "dropped, the median of two; reported, not judged, since it is mostly the runner's disk.",
        "",
        "| read | pages base | pages head | change | cold base ms | cold head ms | verdict |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    pages = perf["pages"] or {}
    for name in READS:
        cell, cold = pages.get(name), perf["cold"].get(name, {})
        cold_cells = " | ".join("" if cold.get(v) is None else f"{cold[v]:,.0f}" for v in VARIANTS) or " | "
        if cell is None:
            lines.append(f"| {name} | | | | {cold_cells} | not counted |")
            continue
        lines.append(
            f"| {name} | {cell['base']['pages']:,} | {cell['head']['pages']:,} | {cell['delta']:+,} "
            f"| {cold_cells} | {MARK[cell['verdict']]} |"
        )
    changed = [(mode, c) for mode, s in perf["statements"].items() if s for c in s["changed"]]
    if changed:
        lines += ["", "<details><summary>Statements that changed, per request</summary>", ""]
        lines += [f"- {mode}: {c['base']} → {c['head']} `{c['query']}`" for mode, c in changed]
        lines += ["", "</details>"]
    lines += ["", "Machine-readable: `perf.json` beside this report.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["prepare", "seed", "turn", "statements", "warm", "cold-reads", "cold"])
    parser.add_argument("--dir", type=Path)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--turn", type=int)
    parser.add_argument("--read", choices=list(READS))
    parser.add_argument("--rep", type=int)
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.dir)
    elif args.step == "seed":
        _seed(args.dir, args.variant, _tenants(args.dir, args.variant)[False])
    elif args.step == "turn":
        turn(args.dir, args.variant, args.turn)
    elif args.step == "statements":
        statements(args.dir, args.variant)
    elif args.step == "warm":
        warm()
    elif args.step == "cold-reads":
        print(" ".join(name for name, read in READS.items() if read.cold))
    else:
        cold(args.dir, args.variant, args.read, args.rep)


if __name__ == "__main__":
    main()

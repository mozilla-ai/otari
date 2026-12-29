# The uv this image installs with, shared by every stage that needs it.
#
# Declared before the first stage so the `uv` stage below can take it: `COPY --from`
# does not expand a variable in an image reference, so the image is pinned through a
# named stage instead of inline. `tests/unit/test_uv_version_pin.py` holds this equal to
# the floor of `required-version` in `pyproject.toml`, which is where the version is decided.
ARG UV_VERSION=0.13.7

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# The admin dashboard bundle is not committed (see .gitignore), so build it here.
#
# Pinned to BUILDPLATFORM: otari-docker.yml publishes linux/amd64 and linux/arm64,
# so without this the whole install + vite build runs a second time under QEMU for
# the non-native arch on every publish. The output is JavaScript, CSS, and PNGs,
# which are architecture-independent, so one native build serves both images.
FROM --platform=$BUILDPLATFORM node:26-slim@sha256:5adad64f9a1fca2d51972caa65983634c8a774eb300d72b20f7f2a0f60368072 AS web

WORKDIR /app/web

# The dashboard is a pnpm project. Corepack reads the `packageManager` field in
# web/package.json, so the image installs with exactly the pnpm the lockfile was
# written by, and the version is pinned in one place rather than here as well.
# Node 26 no longer bundles corepack, hence the install. The prompt would block
# a non-interactive build.
ENV COREPACK_ENABLE_DOWNLOAD_PROMPT=0
RUN npm install --global corepack@latest && corepack enable

# Install from the lockfile alone, so the dependency layer is reused whenever
# only dashboard sources changed. pnpm-workspace.yaml carries the build-script
# approvals (esbuild), without which the install refuses to link Vite's binary.
COPY web/package.json web/pnpm-lock.yaml web/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile

COPY web ./

# web/vite.config.ts writes to ../src/gateway/static/dashboard, so the bundle
# lands at /app/src/gateway/static/dashboard for the runtime stage to copy.
RUN pnpm run build

FROM python:3.14-slim@sha256:0514bc76712d64f8bb48adcb95b1ab0d88c69fee95d62fe4c18ee948bee9b1e1 AS builder

WORKDIR /app

COPY --from=uv /uv /uvx /bin/

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY cli ./cli
COPY any-search ./any-search
COPY any-fetch ./any-fetch
COPY any-vector ./any-vector
COPY any-memory ./any-memory
# The e2b and boxd extras let `sandbox_provider: e2b` or `boxd` work from the published image; the
# adapter imports its SDK only when that provider is selected. The metrics extra keeps
# a Prometheus scrape one config flag away rather than a reinstall, and the redis
# extra a rate limit shared across replicas. Bytecode is compiled here, or every
# fresh container spends its first seconds compiling each dependency it imports.
RUN UV_COMPILE_BYTECODE=1 uv sync --frozen --no-dev --extra e2b --extra boxd --extra metrics --extra redis

FROM python:3.14-slim@sha256:0514bc76712d64f8bb48adcb95b1ab0d88c69fee95d62fe4c18ee948bee9b1e1 AS runtime

WORKDIR /app

# pip before 26.2.2 trusts its vendored certifi, which still carries the
# distrusted emSign roots, whatever the system trust store says.
RUN pip install --no-cache-dir --upgrade "pip>=26.2.2"

# /data holds what must outlive the container: the default SQLite database and
# the secret key file beside it. Created and owned here, before VOLUME, so a new
# volume starts out writable by the otari user. /app/otari-files, the default for
# uploaded files, is here for the same reason: a volume may be mounted on it.
RUN useradd -m -u 1000 otari && mkdir /data /app/otari-files \
    && chown otari:otari /app /app/otari-files /data

COPY --from=builder --chown=otari:otari /app/.venv /app/.venv
COPY --chown=otari:otari src ./src
COPY --chown=otari:otari cli ./cli
COPY --chown=otari:otari any-search ./any-search
COPY --chown=otari:otari any-fetch ./any-fetch
COPY --chown=otari:otari any-vector ./any-vector
COPY --chown=otari:otari any-memory ./any-memory
COPY --from=web --chown=otari:otari /app/src/gateway/static/dashboard ./src/gateway/static/dashboard
COPY --chown=otari:otari alembic ./alembic
COPY --chown=otari:otari alembic.ini ./alembic.ini

USER otari

ENV PATH="/app/.venv/bin:${PATH}"

# The project itself is an editable install, which uv sync does not compile.
RUN python -m compileall -q src cli/src

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:' + (os.environ.get('OTARI_PORT') or '8000') + '/api/v1/health')" || exit 1

ARG OTARI_VERSION=0.0.0-dev
ENV OTARI_VERSION=${OTARI_VERSION}
ENV OTARI_HOST=0.0.0.0
ENV OTARI_PORT=8000
# The default only: a database_url in a mounted config file, or
# OTARI_DATABASE_URL, still wins.
ENV OTARI_DEFAULT_DATABASE_URL=sqlite:////data/otari.db

VOLUME /data

CMD ["otari", "serve"]

# The container the load test drives uv from.
#
# Built rather than pulled, because `ghcr.io/astral-sh/uv` publishes a Python
# flavor or a version, never both, and the flavor tag's uv lags. uv refuses
# every command at any version but the one `pyproject.toml` requires, so this
# installs exactly that one, read from the file itself. The build context is the
# repository root (see docker-compose.yml) so the file is in reach.
FROM python:3.14-slim

COPY pyproject.toml /tmp/pyproject.toml

RUN pip install --no-cache-dir --root-user-action=ignore \
    "uv$(python -c 'import tomllib; print(tomllib.load(open("/tmp/pyproject.toml", "rb"))["tool"]["uv"]["required-version"])')" \
    && rm /tmp/pyproject.toml

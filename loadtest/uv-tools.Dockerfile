# The container the load test drives uv from.
#
# Built rather than pulled, because `ghcr.io/astral-sh/uv` publishes a Python
# flavor or a version, never both, and the flavor tag's uv lags behind the range
# `pyproject.toml` requires, which uv then refuses every command for. This
# installs the release `.tool-versions` names, as CI and the gateway image do.
# The build context is the repository root (see docker-compose.yml) so that file
# is in reach.
FROM python:3.14-slim

COPY .tool-versions /tmp/.tool-versions

RUN pip install --no-cache-dir --root-user-action=ignore \
    "uv==$(awk '$1 == "uv" { print $2 }' /tmp/.tool-versions)" \
    && rm /tmp/.tool-versions

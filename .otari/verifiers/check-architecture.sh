#!/usr/bin/env bash
# --no-project skips the project sync, which can take longer than the verifier timeout.
# --no-config skips `required-version`, which this checkout may have raised past the
# uv running it; with --no-project there is no other project configuration to honor.
set -u

if ! command -v uv >/dev/null 2>&1; then
  echo "The architecture check could not run, because its Python runner is not installed."
  exit 2
fi

uv run --quiet --no-project --no-config --python ">=3.13" python scripts/check_architecture.py
status=$?

if [ "$status" -le 1 ]; then
  exit "$status"
fi
exit 2

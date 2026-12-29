"""Show the Playground's past sessions under the harness its new ones carry.

The Playground runs in a browser, so its sessions were recorded under the browser's
``User-Agent`` product, ``mozilla``, beside every web app that calls the gateway from a
page. New ones are recorded as ``otari-playground``.

A session name is the client's to choose, so a ``playground-`` name proves nothing. A
session moves only where one of its requests was settled as a Playground completion: a
span's ``request_id`` is the ``request_group_id`` of the usage rows it wrote, and the
Playground's carry its own endpoint label. Anything less certain keeps its label.

The downgrade changes nothing. Once this revision has run, the new gateway writes
``otari-playground`` too, so no predicate tells the rows moved here from those, and
putting the browser's label back on either would be the misattribution this revision
removes.

Revision ID: b6d2e8f4a1c7
Revises: c5e7a9b1d3f2
Create Date: 2026-12-16
"""

from collections.abc import Sequence

from alembic import op

revision: str = "b6d2e8f4a1c7"
down_revision: str | None = "c5e7a9b1d3f2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# ``PLAYGROUND_USAGE_ENDPOINT``, as written when this revision was.
_PLAYGROUND_ENDPOINT = "/v1/playground/chat/completions"


def upgrade() -> None:
    op.execute(
        f"""
        UPDATE traces SET harness = 'otari-playground'
        WHERE harness = 'mozilla'
          AND name LIKE 'playground-%'
          AND EXISTS (
            SELECT 1 FROM trace_spans
            JOIN usage_logs ON usage_logs.request_group_id = trace_spans.request_id
            WHERE trace_spans.workspace_id = traces.workspace_id
              AND trace_spans.trace_id = traces.trace_id
              AND usage_logs.endpoint = '{_PLAYGROUND_ENDPOINT}'
          )
        """
    )


def downgrade() -> None:
    pass

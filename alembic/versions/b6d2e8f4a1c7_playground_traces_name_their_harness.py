"""Show the Playground's past sessions under the harness its new ones carry.

The Playground runs in a browser, so its sessions were recorded under the browser's
``User-Agent`` product, ``mozilla``, beside every web app that calls the gateway from a
page. New ones are recorded as ``otari-playground``. A Playground session is named by the
id the Playground gives it, ``playground-<uuid>``, which is what tells it apart here.

Revision ID: b6d2e8f4a1c7
Revises: f9c5e1b74a03
Create Date: 2026-12-16
"""

from collections.abc import Sequence

from alembic import op

revision: str = "b6d2e8f4a1c7"
down_revision: str | None = "f9c5e1b74a03"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("UPDATE traces SET harness = 'otari-playground' WHERE harness = 'mozilla' AND name LIKE 'playground-%'")


def downgrade() -> None:
    op.execute("UPDATE traces SET harness = 'mozilla' WHERE harness = 'otari-playground' AND name LIKE 'playground-%'")

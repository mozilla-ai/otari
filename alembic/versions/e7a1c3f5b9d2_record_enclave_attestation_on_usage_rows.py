"""Record the attestation of the Tinfoil enclave a private request was relayed to.

Before the Tinfoil relay sends a request, Otari verifies that the TLS key the
server presented is the one a Tinfoil attestation names for that host. The
attestation it checked against says which code and hardware served the request,
and cannot be recovered once the enclave is redeployed. ``usage_logs`` gains a
nullable ``enclave_attestation``: null on every row the relay did not write.

Revision ID: e7a1c3f5b9d2
Revises: d3e5f7a9b1c2
Create Date: 2026-12-01
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e7a1c3f5b9d2"
down_revision: str | Sequence[str] | None = "d3e5f7a9b1c2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "usage_logs"


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(_TABLE, sa.Column("enclave_attestation", sa.JSON(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column(_TABLE, "enclave_attestation")

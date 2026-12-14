"""ORM tables for asynchronous batch and video jobs, idempotent completion requests and the stored country file."""

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    String,
    Text,
    Uuid,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column

from gateway.models.base import Base, UtcDateTime
from gateway.models.money import UsdCost

# The settlement sweeps' order, never tried first. SQLite sorts NULLs first and
# refuses NULLS FIRST in an index; PostgreSQL sorts them last unless told.
SWEEP_ORDER_OPS = {"settle_attempted_at": "NULLS FIRST"}
# The jobs the sweeps settle: the deployment paid for them, or a row from before
# that was kept holds funds or an estimate only a deployment-paid job has. A
# locally funded job is accounted when it is read, as before.
SWEPT_BATCHES = (
    "results_accounted_at IS NULL AND ended_at IS NULL"
    " AND (deployment_paid IS TRUE OR (deployment_paid IS NULL AND (held > 0 OR estimate IS NOT NULL)))"
)
SWEPT_VIDEO_JOBS = (
    "accounted_at IS NULL AND ended_at IS NULL AND (deployment_paid IS TRUE OR (deployment_paid IS NULL AND held > 0))"
)


class BatchRecord(Base):
    """Ownership and accounting record for an asynchronous batch job.

    Written at creation time so results accounting can be made idempotent (bill
    and log once, on the first completed retrieval), the batch cost can be folded
    into ``users.spend``, and ownership can be enforced without depending on the
    provider round-tripping the ``otari_user_id`` metadata marker. Batches created
    before this table existed carry no record and fall back to the
    metadata-anchored ownership path in ``api/routes/batches.py``. ``workspace_id``
    additionally anchors which workspace's organization-scoped provider key
    (otari#643) lifecycle calls should resolve credentials from.
    """

    __tablename__ = "batches"

    # Provider-assigned batch id (globally unique per provider), used as the
    # lookup key on retrieve/cancel/results.
    id: Mapped[str] = mapped_column(primary_key=True)
    # Instance/provider name the batch was created against (echoed to clients).
    provider: Mapped[str] = mapped_column()
    # Billed owner, stamped from the authenticated principal at creation. Non-null:
    # this record is the strict ownership anchor, so it must always name an owner.
    # CASCADE: deleting the user drops the ownership record (the user's keys are
    # gone too, and usage_logs remain the billing history).
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), nullable=False, index=True)
    # SET NULL: a key may be revoked while its batch is still in flight.
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="SET NULL"), index=True)
    # The workspace this batch was CREATED in (otari#643 follow-up), so
    # lifecycle calls (retrieve/cancel/results) can resolve organization-scoped
    # credentials from the batch's own origin rather than the retriever's
    # current workspace: a master-key or legitimately cross-workspace retrieval
    # would otherwise use the wrong organization's key, or find none, exactly
    # the failure `api_key_id` going NULL on key revocation already risks for
    # ownership. Nullable and SET NULL, not RESTRICT: batches created before
    # this column existed carry NULL here, which names no workspace to match
    # for credentials, and are reachable by the master key only; a workspace
    # deleted out from under an in-flight batch must not block that delete.
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="SET NULL"), index=True
    )
    model: Mapped[str] = mapped_column()
    # Where the hosted provider or region the batch was submitted to declared it
    # keeps data, as declared at submission; its result usage rows record this,
    # not a later declaration. NULL for a batch not served by the deployment,
    # one served where nothing was declared, and one submitted before this column.
    data_location: Mapped[str | None] = mapped_column(String(16), default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    # NULL until the first completed results retrieval, or the settlement sweep,
    # accounts the batch; the atomic NULL -> now transition is the idempotency
    # gate for billing/logging.
    results_accounted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # The hold a deployment-paid batch claims on its organization's funds from its
    # creation, ended when its results are charged or it ends without them; NULL
    # once ended, and for a batch nobody holds for.
    held: Mapped[Decimal | None] = mapped_column(UsdCost())
    # The name the billing port holds ``held`` under, which ends it.
    hold_id: Mapped[str | None] = mapped_column(String(64))
    # What a deployment-paid batch's lines were estimated to cost, kept apart
    # from the hold, which a plan-funded batch never places: a batch the
    # provider stops part way is charged its finished share of this.
    estimate: Mapped[Decimal | None] = mapped_column(UsdCost())
    # Whether the deployment paid for the credential that took the batch, so its
    # settlement charges as its creation was funded whatever the provider's
    # config says later. NULL for a batch recorded before this column, which
    # settles by the current config.
    deployment_paid: Mapped[bool | None] = mapped_column(Boolean)
    # When the batch ended without results to account (failed, cancelled or
    # expired), so the sweep stops asking.
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When the settlement sweep last picked the batch, so it asks about the
    # least recently tried first and one that keeps failing holds back no other.
    settle_attempted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        Index(
            "ix_batches_unsettled",
            "settle_attempted_at",
            "created_at",
            "id",
            postgresql_ops=SWEEP_ORDER_OPS,
            postgresql_where=text(SWEPT_BATCHES),
            sqlite_where=text(SWEPT_BATCHES),
        ),
    )


VIDEO_JOBS_TABLE = "video_jobs"


class VideoJobRecord(Base):
    """One video generation job a caller started here, and whether it has been billed.

    Written when the provider accepts the job. The row anchors ownership (a
    caller reads only their own jobs) and names the provider instance to ask
    about the job, which the provider's id alone cannot. ``accounted_at`` is
    NULL until the first retrieval that finds the job completed bills it; that
    atomic transition is what bills a job once.
    """

    __tablename__ = VIDEO_JOBS_TABLE

    # The provider's job id, which every later call on the job carries.
    id: Mapped[str] = mapped_column(primary_key=True)
    # The instance the job was created on, so later calls ask the same provider.
    provider: Mapped[str] = mapped_column()
    model: Mapped[str] = mapped_column()
    # CASCADE: the record means nothing without its owner; the usage rows stay as the billing history.
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    # SET NULL: a key may be revoked while its job is still running.
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="SET NULL"), index=True)
    # The workspace the job was created in, whose organization's credentials and rates every later call uses.
    workspace_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("workspace.id", ondelete="SET NULL"), index=True
    )
    # The length the request asked for, which prices the job when the provider reports none.
    seconds: Mapped[int | None] = mapped_column(Integer)
    # What the request asked for that a price's rules may name; the job is billed
    # when it completes, after the request is gone. ``None`` where it did not say.
    resolution: Mapped[str | None] = mapped_column(String(64))
    aspect_ratio: Mapped[str | None] = mapped_column(String(64))
    input_video: Mapped[bool | None] = mapped_column(Boolean)
    generate_audio: Mapped[bool | None] = mapped_column(Boolean)
    # Whether the job's cost folds into the owner's spend: false for a key exempt
    # from budgets, decided when the job starts, so a key revoked since cannot change it.
    counts_toward_budget: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())
    # Whether the job ran on a credential an organization supplied (its key, or an
    # endpoint it named), decided when the job starts, so its output is held to
    # public addresses however that provider is keyed when the output is read.
    # NULL for a job started before this was recorded.
    on_tenant_credential: Mapped[bool | None] = mapped_column(Boolean, default=None)
    created_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))
    accounted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # What a completed job reported, kept because a provider that renders inside
    # the start call has no job to look up later: its length, what the provider
    # charged for it, and where its video is.
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_seconds: Mapped[int | None] = mapped_column(Integer)
    completed_cost: Mapped[Decimal | None] = mapped_column(UsdCost())
    output_url: Mapped[str | None] = mapped_column(Text)
    output_mime_type: Mapped[str | None] = mapped_column(String(255))
    # The hold a deployment-paid job claims on its organization's funds from its
    # start, ended when the job is charged or ends uncharged; NULL once ended,
    # and for a job nobody holds for.
    held: Mapped[Decimal | None] = mapped_column(UsdCost())
    # The name the billing port holds ``held`` under, which ends it.
    hold_id: Mapped[str | None] = mapped_column(String(64))
    # Whether the deployment paid for the credential that started the job, so
    # its settlement charges as its start was funded whatever the provider's
    # config says later. NULL for a job recorded before this column, which
    # settles by the current config.
    deployment_paid: Mapped[bool | None] = mapped_column(Boolean)
    # When the job ended without a charge (it failed, or the sweep gave up on it), so the sweep stops asking.
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When the settlement sweep last picked the job, so it asks about the least
    # recently tried first and one that keeps failing holds back no other.
    settle_attempted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        Index(
            "ix_video_jobs_unsettled",
            "settle_attempted_at",
            "created_at",
            "id",
            postgresql_ops=SWEEP_ORDER_OPS,
            postgresql_where=text(SWEPT_VIDEO_JOBS),
            sqlite_where=text(SWEPT_VIDEO_JOBS),
        ),
    )


IDEMPOTENCY_TABLE = "idempotency_keys"


class IdempotencyState(StrEnum):
    """Where the request holding an idempotency key has got to."""

    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class IdempotencyRecord(Base):
    """One ``Idempotency-Key`` a caller sent, and the response it produced.

    A row is claimed ``in_progress`` before the provider is called and becomes
    ``completed`` with the response once the request succeeds. A request that
    fails deletes its claim, so a retry runs it again: a failed request is not
    billed, so running it again is not billing twice.
    """

    __tablename__ = IDEMPOTENCY_TABLE

    # Who may reuse the key: ``key:<api key id>``, or ``master:<user id>`` for the
    # master key. Two callers can never see each other's responses.
    scope: Mapped[str] = mapped_column(String(255), primary_key=True)
    idempotency_key: Mapped[str] = mapped_column(String(255), primary_key=True)
    # SHA-256 of the endpoint and the canonical request body, so a key reused
    # for a different request is refused rather than answered with another result.
    request_hash: Mapped[str] = mapped_column(String(64))
    # Changes on every claim, so a request whose claim was taken over cannot
    # complete or delete the claim that replaced it.
    claim_token: Mapped[str] = mapped_column(String(36))
    state: Mapped[str] = mapped_column(String(16))
    # CASCADE: the scope dies with the user or key it names.
    user_id: Mapped[str] = mapped_column(ForeignKey("users.user_id", ondelete="CASCADE"), index=True)
    api_key_id: Mapped[str | None] = mapped_column(ForeignKey("api_keys.id", ondelete="CASCADE"), index=True)
    status_code: Mapped[int | None] = mapped_column(Integer)
    response_body: Mapped[str | None] = mapped_column(Text)
    response_headers: Mapped[dict[str, str] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))
    # Past this, an ``in_progress`` claim is presumed abandoned and a retry may take it over.
    locked_until: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


COUNTRY_DATABASE_TABLE = "country_database"


class StoredCountryDatabase(Base):
    """The MaxMind DB country file an operator uploaded, which every replica reads.

    One row at most, held to ``id = 1``. A table of its own keeps the file's
    bytes out of every other query.
    """

    __tablename__ = COUNTRY_DATABASE_TABLE
    __table_args__ = (CheckConstraint("id = 1", name="ck_country_database_one_row"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False, default=1)
    content: Mapped[bytes] = mapped_column(LargeBinary)
    # The file's own metadata: GeoLite2-Country, DBIP-Country-Lite and so on.
    database_type: Mapped[str] = mapped_column(String(255))
    built_at: Mapped[datetime] = mapped_column(UtcDateTime())
    size_bytes: Mapped[int] = mapped_column(Integer)
    # What a replica compares with the file it has open, so it reads the bytes only when they change.
    sha256: Mapped[str] = mapped_column(String(64))
    uploaded_at: Mapped[datetime] = mapped_column(UtcDateTime(), default=lambda: datetime.now(UTC))

"""Deleting one's own account (`DELETE /api/v1/auth/account`), end to end against PostgreSQL."""

import asyncio
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session
from sqlmodel import col

from gateway.adapters.file_storage_adapter import LocalDirFileStore
from gateway.api.deps import get_telemetry_storage_port
from gateway.api.deps.vector_stores import get_vector_database_opener
from gateway.auth.models import hash_key
from gateway.core.config import API_KEY_HEADER, API_ROOT
from gateway.log_config import logger
from gateway.models.api_keys import APIKey, DisabledReason
from gateway.models.files import FileObject
from gateway.models.guardrails import OrganizationGuardrail, OrganizationGuardrailDefinition
from gateway.models.identity import ErasedAccount, OIDCConnection
from gateway.models.organizations import OrganizationInvitation
from gateway.models.platform import RuntimeSetting
from gateway.models.provider_keys import OrgProviderKey
from gateway.models.providers import ProviderEndpoint
from gateway.models.tenancy import DashboardSession, Organization, OrganizationMember, User, Workspace
from gateway.models.tools import McpSharedConnection, McpUserConnection, OrgWebSearchKey, WorkspaceMcpServer
from gateway.models.usage import UsageLog
from gateway.models.users import User as BillingUser
from gateway.models.vector_stores import (
    ForgottenVectorStore,
    VectorDatabaseConnection,
    VectorStore,
    VectorStoreFile,
    VectorStoreJob,
    VectorStoreLeftover,
    VectorStoreRemovalDatabase,
)
from gateway.repositories.vector_stores import vector_database_connection_repository as vector_store_repositories_module
from gateway.services.dashboard_session_service import SESSION_COOKIE_NAME, hash_session_token
from gateway.services.password_service import hash_password
from gateway.services.secret_box import generate_secret_key
from gateway.services.tenancy.provisioning_service import BOOTSTRAP_IDENTITY_KEY
from gateway.services.vector_stores import VectorStoreCreators
from gateway.services.vector_stores import _service as vector_store_service_module
from gateway.services.vector_stores._database import operator_identity

from ._lock_waits import lock_waiters, until_a_session_waits_on_a_lock
from ._vector_database_fake import FakeDatabases
from .conftest import ALL_KEY_SCOPES_HELD

PASSWORD = "a-real-password"  # pragma: allowlist secret
EMAIL = "ada@example.com"


@dataclass(frozen=True)
class Account:
    identity_id: uuid.UUID
    organization_id: uuid.UUID
    workspace_id: uuid.UUID
    service_key_id: str
    usage_id: str
    file_id: str
    session_token: str


@pytest.fixture
def tmp_file_store(client: TestClient, tmp_path: Path) -> None:
    """Bind a local blob store, so the deletion is built with the files service."""
    cast(Any, client.app).state.file_store = LocalDirFileStore(str(tmp_path))


def _add_account(
    session_factory: Callable[[], Session],
    *,
    email: str = EMAIL,
    password: str | None = PASSWORD,
    organization_id: uuid.UUID | None = None,
    role: str = "owner",
) -> Account:
    """An account with an organization of its own (or a membership in ``organization_id``), a key, usage and a file."""
    session = session_factory()
    try:
        if organization_id is None:
            organization = Organization(name="Ada Lovelace's organization", slug=f"ada-{uuid.uuid4().hex[:8]}")
            session.add(organization)
            session.flush()
            organization_id = organization.id
        workspace = Workspace(organization_id=organization_id, name=f"Ada's workspace {uuid.uuid4().hex[:6]}")
        identity = User(
            email=email,
            full_name="Ada Lovelace",
            hashed_password=hash_password(password) if password is not None else None,
            active_organization_id=organization_id,
        )
        session.add_all([workspace, identity])
        session.flush()
        session.add(OrganizationMember(organization_id=organization_id, user_id=identity.id, role=role))
        billing_id = str(identity.id)
        session.add(BillingUser(user_id=billing_id, alias=email))
        session.flush()
        session.add(BillingUser(user_id=str(uuid.uuid4()), parent_user_id=billing_id, external_id="customer-7"))
        # A key another owner holds in the same workspace, as an organization's service key does.
        service_owner = BillingUser(user_id=f"svc_{uuid.uuid4().hex}", alias="Service")
        session.add(service_owner)
        session.flush()
        own_key = APIKey(id=str(uuid.uuid4()), key_hash=uuid.uuid4().hex, workspace_id=workspace.id, user_id=billing_id)
        service_key = APIKey(
            id=str(uuid.uuid4()), key_hash=uuid.uuid4().hex, workspace_id=workspace.id, user_id=service_owner.user_id
        )
        session.add_all([own_key, service_key])
        session.flush()
        usage = UsageLog(
            workspace_id=workspace.id,
            api_key_id=own_key.id,
            user_id=billing_id,
            model="gpt-4o-mini",
            endpoint="/v1/chat/completions",
            total_tokens=42,
            status="success",
            tags={"customer": "Ada"},
            source_label="ada-laptop",
            safety_identifier="ada-at-example",
            error_message="Unknown user ada@example.com",
        )
        file = FileObject(
            user_id=billing_id,
            workspace_id=workspace.id,
            filename="ada-medical-notes.pdf",
            mime_type="application/pdf",
            bytes=3,
            storage_ref="ref-ada",
        )
        token = f"otari-sess-{uuid.uuid4().hex}"
        session.add_all(
            [
                usage,
                file,
                DashboardSession(
                    token_hash=hash_session_token(token),
                    user_id=identity.id,
                    created_at=datetime.now(UTC),
                    expires_at=datetime.now(UTC) + timedelta(hours=12),
                ),
            ]
        )
        session.commit()
        return Account(
            identity_id=identity.id,
            organization_id=organization_id,
            workspace_id=workspace.id,
            service_key_id=service_key.id,
            usage_id=usage.id,
            file_id=file.id,
            session_token=token,
        )
    finally:
        session.close()


def _delete(client: TestClient, account: Account, **body: Any) -> Any:
    client.cookies.set(SESSION_COOKIE_NAME, account.session_token)
    return client.request("DELETE", f"{API_ROOT}/auth/account", json={"confirm_email": EMAIL, **body})


def _identity_exists(session_factory: Callable[[], Session], identity_id: uuid.UUID) -> bool:
    session = session_factory()
    try:
        return session.get(User, identity_id) is not None
    finally:
        session.close()


def test_deleting_an_account_erases_the_person_and_keeps_anonymous_usage(
    client: TestClient,
    db_session_factory: Callable[[], Session],
    tmp_file_store: None,
) -> None:
    account = _add_account(db_session_factory)

    response = _delete(client, account, current_password=PASSWORD)

    assert response.status_code == 204, response.text
    cleared = response.headers["set-cookie"]
    assert cleared.startswith(f"{SESSION_COOKIE_NAME}=")
    assert "Max-Age=0" in cleared
    session = db_session_factory()
    try:
        assert session.get(User, account.identity_id) is None
        assert session.query(DashboardSession).filter(col(DashboardSession.user_id) == account.identity_id).count() == 0
        assert session.get(BillingUser, str(account.identity_id)) is None
        assert session.query(BillingUser).filter(BillingUser.parent_user_id == str(account.identity_id)).count() == 0

        usage = session.get(UsageLog, account.usage_id)
        assert usage is not None
        assert usage.total_tokens == 42
        assert usage.user_id is not None and usage.user_id != str(account.identity_id)
        assert usage.tags is None
        assert usage.source_label is None
        assert usage.safety_identifier is None
        assert usage.error_message is None
        tombstone = session.get(BillingUser, usage.user_id)
        assert tombstone is not None
        assert tombstone.alias is None
        assert tombstone.deleted_at is not None

        file = session.get(FileObject, account.file_id)
        assert file is not None
        assert file.user_id == usage.user_id
        assert file.filename == "deleted"
        assert file.deleted_at is not None

        organization = session.get(Organization, account.organization_id)
        assert organization is not None
        assert organization.name == "Deleted organization"
        assert organization.slug == f"deleted-{account.organization_id.hex}"
        service_key = session.get(APIKey, account.service_key_id)
        assert service_key is not None
        assert service_key.is_active is False
        assert service_key.disabled_reason == DisabledReason.REVOKED

        assert session.get(ErasedAccount, account.identity_id) is not None
    finally:
        session.close()


def test_a_deleted_accounts_private_vector_store_stays_private_with_no_creator(
    client: TestClient, db_session_factory: Callable[[], Session], tmp_file_store: None
) -> None:
    account = _add_account(db_session_factory)
    session = db_session_factory()
    try:
        store = VectorStore(
            workspace_id=account.workspace_id,
            collection_name="otari_vs_ada_v1",
            embedding_model="openai:text-embedding-3-small",
            created_by=str(account.identity_id),
        )
        session.add(store)
        session.commit()
        store_id = store.id
    finally:
        session.close()

    assert _delete(client, account, current_password=PASSWORD).status_code == 204

    session = db_session_factory()
    try:
        kept = session.get(VectorStore, store_id)
        # Not deleted, since deleting an account never reaches a vector database, and not shared either.
        assert kept is not None
        assert (kept.visibility, kept.created_by) == ("private", None)
    finally:
        session.close()


def test_a_deletion_and_an_attach_to_the_accounts_store_take_turns_rather_than_deadlock(
    client: TestClient, db_session_factory: Callable[[], Session], tmp_file_store: None
) -> None:
    """An attach holds the store, then queues a job naming the key's user, which takes a lock on that user. The
    deletion clears the store's creator too, so it must do that before it locks the user, not as the user goes."""
    account = _add_account(db_session_factory)
    creator = str(account.identity_id)
    attach = db_session_factory()
    deleted: list[int] = []
    try:
        store = VectorStore(
            workspace_id=account.workspace_id,
            collection_name="otari_vs_ada_v1",
            embedding_model="openai:text-embedding-3-small",
            created_by=creator,
        )
        attach.add(store)
        attach.commit()
        store_id = store.id
        attach.execute(select(VectorStore).where(VectorStore.id == store_id).with_for_update())
        deletion = threading.Thread(
            target=lambda: deleted.append(_delete(client, account, current_password=PASSWORD).status_code)
        )
        deletion.start()
        asyncio.run(until_a_session_waits_on_a_lock(db_session_factory))
        attach.add(VectorStoreFile(vector_store_id=store_id, file_id="file-ada", chunking_strategy={}))
        attach.flush()
        attach.add(
            VectorStoreJob(
                vector_store_id=store_id,
                workspace_id=account.workspace_id,
                file_id="file-ada",
                kind="ingest_file",
                user_id=creator,
                generation=uuid.uuid4(),
            )
        )
        attach.commit()
        deletion.join(30)
        assert deleted == [204]
        attach.expire_all()
        kept = attach.get(VectorStore, store_id)
        assert kept is not None and kept.created_by is None
        assert attach.query(VectorStoreJob).filter(VectorStoreJob.vector_store_id == store_id).one().user_id is None
    finally:
        attach.close()


def test_a_deletion_and_a_worker_that_goes_on_to_change_the_accounts_store_take_turns(
    client: TestClient, db_session_factory: Callable[[], Session], tmp_file_store: None
) -> None:
    """The worker shares the store, locks the attachment and its job, and only then writes to the store: it pins the
    model or records the collection. A deletion that got past the store meanwhile would wait on the job."""
    account = _add_account(db_session_factory)
    creator = str(account.identity_id)
    worker = db_session_factory()
    deleted: list[int] = []
    try:
        store = VectorStore(
            workspace_id=account.workspace_id,
            collection_name="otari_vs_ada_v1",
            embedding_model="openai:text-embedding-3-small",
            created_by=creator,
        )
        worker.add(store)
        worker.flush()
        store_id = store.id
        # No attaching user, so the attachment is no second place for the two to meet: the job is.
        worker.add(VectorStoreFile(vector_store_id=store_id, file_id="file-ada", chunking_strategy={}))
        worker.flush()
        worker.add(VectorStoreJob(vector_store_id=store_id, file_id="file-ada", kind="ingest_file", user_id=creator))
        worker.commit()
        shared = select(VectorStore.id).where(VectorStore.id == store_id)
        worker.execute(shared.with_for_update(read=True, key_share=True))
        worker.execute(select(VectorStoreFile).where(VectorStoreFile.file_id == "file-ada").with_for_update())
        worker.execute(select(VectorStoreJob).with_for_update())
        deletion = threading.Thread(
            target=lambda: deleted.append(_delete(client, account, current_password=PASSWORD).status_code)
        )
        deletion.start()
        asyncio.run(until_a_session_waits_on_a_lock(db_session_factory))
        worker.execute(
            update(VectorStore).where(VectorStore.id == store_id).values(embedding_target="text-embedding-3-small")
        )
        worker.commit()
        deletion.join(30)

        assert deleted == [204]
        worker.expire_all()
        kept = worker.get(VectorStore, store_id)
        assert kept is not None and (kept.created_by, kept.embedding_target) == (None, "text-embedding-3-small")
    finally:
        worker.close()


@pytest.mark.parametrize("removed", ["store", "file"])
def test_a_removal_and_a_deletion_take_turns_and_the_removal_left_behind_names_no_one(
    client: TestClient,
    db_session_factory: Callable[[], Session],
    tmp_file_store: None,
    monkeypatch: pytest.MonkeyPatch,
    removed: str,
) -> None:
    """The removal copies the store's creator into what it leaves for the worker; the deletion clears it there only
    once the removal that holds the store is committed."""
    config = cast(Any, client.app).state.config
    monkeypatch.setattr(config, "vector_store_database_provider", "qdrant")
    monkeypatch.setattr(config, "vector_store_database_url", "http://qdrant.internal:6333")
    monkeypatch.setattr(config, "vector_store_database_name", "shared-qdrant")
    owner = _add_account(db_session_factory, email="owner@example.com")
    account = _add_account(db_session_factory, organization_id=owner.organization_id, role="member")
    token = "otari-a-colleagues-key"  # pragma: allowlist secret
    with db_session_factory() as session:
        key = session.get(APIKey, account.service_key_id)
        assert key is not None
        key.key_hash, key.scopes = hash_key(token), ALL_KEY_SCOPES_HELD
        for store_id in ("vs_a", "vs_b"):
            session.add(
                VectorStore(
                    id=store_id,
                    workspace_id=account.workspace_id,
                    operator_database=operator_identity("qdrant", "http://qdrant.internal:6333"),
                    collection_name=f"otari_{store_id}_v1",
                    collection_created=True,
                    embedding_model="openai:text-embedding-3-small",
                    created_by=str(account.identity_id),
                    visibility="workspace",
                )
            )
        session.flush()
        session.add(VectorStoreFile(vector_store_id="vs_b", file_id="file-b", chunking_strategy={}))
        session.flush()
        session.add(
            VectorStoreJob(
                vector_store_id="vs_b", file_id="file-b", kind="ingest_file", user_id=str(owner.identity_id), attempts=1
            )
        )
        session.commit()
    databases = FakeDatabases()
    app = cast(Any, client.app)
    app.dependency_overrides[get_vector_database_opener] = lambda: databases
    holder: Any = vector_store_service_module.VectorStoreService
    hold = holder._store
    deleted: list[int] = []
    deletion = threading.Thread(
        target=lambda: deleted.append(_delete(client, account, current_password=PASSWORD).status_code)
    )

    async def hold_then_let_the_deletion_in(self: Any, *args: Any, **kwargs: Any) -> VectorStore | None:
        held: VectorStore | None = await hold(self, *args, **kwargs)
        deletion.start()
        await until_a_session_waits_on_a_lock(db_session_factory)
        return held

    monkeypatch.setattr(holder, "_store", hold_then_let_the_deletion_in)
    path = "vs_b" if removed == "store" else "vs_b/files/file-b"
    try:
        response = client.delete(f"{API_ROOT}/vector_stores/{path}", headers={API_KEY_HEADER: f"Bearer {token}"})
        deletion.join(30)
    finally:
        app.dependency_overrides.pop(get_vector_database_opener, None)

    assert (response.status_code, deleted) == (200, [204]), response.text
    with db_session_factory() as session:
        kept = session.get(VectorStore, "vs_a")
        assert kept is not None and kept.created_by is None
        (leftover,) = session.execute(select(VectorStoreLeftover)).scalars()
        assert (leftover.vector_store_id, leftover.created_by) == ("vs_b", None)


@pytest.mark.parametrize("created_by", ["a colleague", "the erased account"])
def test_an_erased_accounts_files_leave_the_stores_they_were_attached_to_naming_no_one_erased(
    client: TestClient, db_session_factory: Callable[[], Session], tmp_file_store: None, created_by: str
) -> None:
    owner = _add_account(db_session_factory, email="owner@example.com")
    account = _add_account(db_session_factory, organization_id=owner.organization_id, role="member")
    creator = owner if created_by == "a colleague" else account
    with db_session_factory() as session:
        session.add(
            VectorStore(
                id="vs_team",
                workspace_id=account.workspace_id,
                operator_database=operator_identity("qdrant", "http://qdrant.internal:6333"),
                name="team notes",
                collection_name="otari_vs_team_v1",
                collection_created=True,
                embedding_model="openai:text-embedding-3-small",
                created_by=str(creator.identity_id),
                visibility="workspace",
            )
        )
        session.flush()
        session.add(
            VectorStoreFile(
                vector_store_id="vs_team",
                file_id=account.file_id,
                chunking_strategy={},
                attached_by=str(account.identity_id),
            )
        )
        session.flush()
        session.add(
            VectorStoreJob(
                vector_store_id="vs_team",
                file_id=account.file_id,
                kind="ingest_file",
                user_id=str(account.identity_id),
                attempts=1,
            )
        )
        session.commit()

    assert _delete(client, account, current_password=PASSWORD).status_code == 204

    with db_session_factory() as session:
        assert session.get(VectorStoreFile, ("vs_team", account.file_id)) is None
        (leftover,) = session.execute(select(VectorStoreLeftover)).scalars()
        assert (leftover.vector_store_id, leftover.file_id) == ("vs_team", account.file_id)
        assert leftover.created_by == (str(owner.identity_id) if creator is owner else None)
        erased = {str(account.identity_id), account.usage_id, EMAIL}
        assert erased.isdisjoint(
            str(value) for value in (leftover.created_by, leftover.vector_store_name, *leftover.collection_names)
        )


def test_a_deletion_locks_the_stores_holding_the_accounts_files_with_the_rest(
    client: TestClient, db_session_factory: Callable[[], Session], tmp_file_store: None
) -> None:
    """Locked one by one as each file's removal reaches them, two deletions whose files sit in each other's stores
    would wait on each other; held up front in id order with every other store, they take turns."""
    owner = _add_account(db_session_factory, email="owner@example.com")
    account = _add_account(db_session_factory, organization_id=owner.organization_id, role="member")
    with db_session_factory() as session:
        session.add(
            VectorStore(
                id="vs_colleague",
                workspace_id=account.workspace_id,
                collection_name="otari_vs_colleague_v1",
                embedding_model="openai:text-embedding-3-small",
                created_by=str(owner.identity_id),
                visibility="workspace",
            )
        )
        session.flush()
        session.add(
            VectorStoreFile(
                vector_store_id="vs_colleague",
                file_id=account.file_id,
                chunking_strategy={},
                attached_by=str(owner.identity_id),
            )
        )
        session.commit()
    worker = db_session_factory()
    deleted: list[int] = []
    try:
        shared = select(VectorStore.id).where(VectorStore.id == "vs_colleague")
        worker.execute(shared.with_for_update(read=True, key_share=True))
        deletion = threading.Thread(
            target=lambda: deleted.append(_delete(client, account, current_password=PASSWORD).status_code)
        )
        deletion.start()
        asyncio.run(until_a_session_waits_on_a_lock(db_session_factory))
        worker.commit()
        deletion.join(30)
    finally:
        worker.close()

    assert deleted == [204]
    with db_session_factory() as session:
        assert session.get(VectorStoreFile, ("vs_colleague", account.file_id)) is None


def test_a_deletion_takes_the_accounts_files_before_the_stores_holding_them(
    client: TestClient, db_session_factory: Callable[[], Session], tmp_file_store: None
) -> None:
    """A file delete or the sweep holds the file, then the stores holding it. A deletion holding those stores while
    it waited on the file would wait on them in turn."""
    owner = _add_account(db_session_factory, email="owner@example.com")
    account = _add_account(db_session_factory, organization_id=owner.organization_id, role="member")
    with db_session_factory() as session:
        session.add(
            VectorStore(
                id="vs_colleague",
                workspace_id=account.workspace_id,
                collection_name="otari_vs_colleague_v1",
                embedding_model="openai:text-embedding-3-small",
                created_by=str(owner.identity_id),
                visibility="workspace",
            )
        )
        session.flush()
        session.add(
            VectorStoreFile(
                vector_store_id="vs_colleague",
                file_id=account.file_id,
                chunking_strategy={},
                attached_by=str(owner.identity_id),
            )
        )
        session.commit()
    file_delete = db_session_factory()
    deleted: list[int] = []
    try:
        file_delete.execute(select(FileObject).where(FileObject.id == account.file_id).with_for_update())
        deletion = threading.Thread(
            target=lambda: deleted.append(_delete(client, account, current_password=PASSWORD).status_code)
        )
        deletion.start()
        asyncio.run(until_a_session_waits_on_a_lock(db_session_factory))
        # The deletion waits on the file while holding no store, so the file delete gets its store at once.
        file_delete.execute(text("SET LOCAL lock_timeout = '2s'"))
        file_delete.execute(
            select(VectorStore.id).where(VectorStore.id == "vs_colleague").with_for_update(read=True, key_share=True)
        )
        file_delete.commit()
        deletion.join(30)
    finally:
        file_delete.close()

    assert deleted == [204]


def test_an_attach_to_a_colleagues_store_that_meets_a_deletion_fails_alone(
    client: TestClient,
    db_session_factory: Callable[[], Session],
    tmp_file_store: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The deletion holds the user, and goes on to delete the key. The attachment names the user and is written before
    the job names the key, so the attach waits on the user holding nothing the deletion needs."""
    account = _add_account(db_session_factory)
    owner = _add_account(db_session_factory, email="owner@example.com")
    leaving = str(account.identity_id)
    attach = db_session_factory()
    has_creator = VectorStoreCreators.has_creator
    attaching: list[threading.Thread] = []
    failures: list[str] = []
    try:
        store = VectorStore(
            workspace_id=account.workspace_id,
            collection_name="otari_vs_shared_v1",
            embedding_model="openai:text-embedding-3-small",
            created_by=str(owner.identity_id),
            visibility="workspace",
        )
        attach.add(store)
        attach.commit()
        store_id = store.id
        key_id = attach.execute(select(APIKey.id).where(APIKey.user_id == leaving)).scalar_one()

        def attach_now() -> None:
            try:
                attach.execute(select(VectorStore).where(VectorStore.id == store_id).with_for_update())
                attach.add(
                    VectorStoreFile(
                        vector_store_id=store_id, file_id="file-ada", chunking_strategy={}, attached_by=leaving
                    )
                )
                attach.flush()
                attach.add(
                    VectorStoreJob(
                        vector_store_id=store_id,
                        file_id="file-ada",
                        kind="ingest_file",
                        user_id=leaving,
                        api_key_id=key_id,
                    )
                )
                attach.commit()
            except DBAPIError as exc:
                failures.append(str(exc.orig))
                attach.rollback()

        async def attach_once_the_user_is_held(self: VectorStoreCreators, user_ids: Any) -> bool:
            found = await has_creator(self, user_ids)
            if not attaching:
                attaching.append(threading.Thread(target=attach_now))
                attaching[0].start()
                await until_a_session_waits_on_a_lock(db_session_factory)
            return found

        monkeypatch.setattr(VectorStoreCreators, "has_creator", attach_once_the_user_is_held)
        response = _delete(client, account, current_password=PASSWORD)
        attaching[0].join(30)

        assert response.status_code == 204, response.text
        assert len(failures) == 1
        assert "fk_vector_store_files_attached_by" in failures[0]
    finally:
        attach.close()


def test_a_deletion_and_a_resume_of_the_accounts_file_in_a_colleagues_store_take_turns(
    client: TestClient, db_session_factory: Callable[[], Session], tmp_file_store: None
) -> None:
    """A resume holds the store, the attachment and its job, then names the user's key on the job. The deletion
    clears the user from that attachment, so it must wait on the store before it locks the user."""
    account = _add_account(db_session_factory)
    owner = _add_account(db_session_factory, email="owner@example.com")
    leaving = str(account.identity_id)
    resume = db_session_factory()
    deleted: list[int] = []
    try:
        store = VectorStore(
            workspace_id=account.workspace_id,
            collection_name="otari_vs_shared_v1",
            embedding_model="openai:text-embedding-3-small",
            created_by=str(owner.identity_id),
            visibility="workspace",
        )
        resume.add(store)
        resume.flush()
        store_id = store.id
        resume.add(
            VectorStoreFile(vector_store_id=store_id, file_id="file-ada", chunking_strategy={}, attached_by=leaving)
        )
        resume.flush()
        resume.add(VectorStoreJob(vector_store_id=store_id, file_id="file-ada", kind="ingest_file", user_id=leaving))
        resume.commit()
        key_id = resume.execute(select(APIKey.id).where(APIKey.user_id == leaving)).scalar_one()
        resume.execute(select(VectorStore).where(VectorStore.id == store_id).with_for_update())
        resume.execute(select(VectorStoreFile).where(VectorStoreFile.file_id == "file-ada").with_for_update())
        job = resume.execute(select(VectorStoreJob).with_for_update()).scalar_one()
        deletion = threading.Thread(
            target=lambda: deleted.append(_delete(client, account, current_password=PASSWORD).status_code)
        )
        deletion.start()
        asyncio.run(until_a_session_waits_on_a_lock(db_session_factory))
        job.api_key_id = key_id
        resume.commit()
        deletion.join(30)

        assert deleted == [204]
        resume.expire_all()
        file = resume.get(VectorStoreFile, (store_id, "file-ada"))
        kept = resume.get(VectorStore, store_id)
        assert file is not None and file.attached_by is None
        assert kept is not None and kept.created_by == str(owner.identity_id)
    finally:
        resume.close()


def test_a_store_created_while_its_creators_account_is_deleted_is_cleared_without_a_deadlock(
    client: TestClient,
    db_session_factory: Callable[[], Session],
    tmp_file_store: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The store commits after the deletion cleared the account's stores and before it locks the user, and an attach
    then holds it. Cleared as the user goes, it would wait on the attach, which waits on the user."""
    account = _add_account(db_session_factory)
    creator = str(account.identity_id)
    forget_creators = VectorStoreCreators.forget_creators
    attach = db_session_factory()
    attached: list[threading.Thread] = []
    failures: list[BaseException] = []
    stores: list[str] = []

    def attach_once_the_deletion_waits() -> None:
        try:
            asyncio.run(until_a_session_waits_on_a_lock(db_session_factory))
            attach.add(VectorStoreFile(vector_store_id=stores[0], file_id="file-ada", chunking_strategy={}))
            attach.flush()
            attach.add(
                VectorStoreJob(
                    vector_store_id=stores[0],
                    workspace_id=account.workspace_id,
                    file_id="file-ada",
                    kind="ingest_file",
                    user_id=creator,
                    generation=uuid.uuid4(),
                )
            )
            attach.commit()
        except BaseException as exc:  # noqa: BLE001 - the outcome is the assertion
            attach.rollback()
            failures.append(exc)

    async def forget_then_create(self: VectorStoreCreators, user_ids: Any, file_ids: Any) -> None:
        await forget_creators(self, user_ids, file_ids)
        if attached:
            return
        store = VectorStore(
            workspace_id=account.workspace_id,
            collection_name="otari_vs_late_v1",
            embedding_model="openai:text-embedding-3-small",
            created_by=creator,
        )
        attach.add(store)
        attach.commit()
        stores.append(store.id)
        attach.execute(select(VectorStore).where(VectorStore.id == store.id).with_for_update())
        attached.append(threading.Thread(target=attach_once_the_deletion_waits))
        attached[0].start()

    monkeypatch.setattr(VectorStoreCreators, "forget_creators", forget_then_create)
    try:
        response = _delete(client, account, current_password=PASSWORD)
        attached[0].join(30)

        assert failures == []
        assert response.status_code == 204, response.text
        kept = attach.get(VectorStore, stores[0], populate_existing=True)
        assert kept is not None
        assert (kept.visibility, kept.created_by) == ("private", None)
    finally:
        attach.close()


def test_a_deletion_that_keeps_finding_new_stores_says_so_and_deletes_nothing(
    client: TestClient,
    db_session_factory: Callable[[], Session],
    tmp_file_store: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    account = _add_account(db_session_factory)

    async def always(self: VectorStoreCreators, user_ids: Any) -> bool:
        return True

    monkeypatch.setattr(VectorStoreCreators, "has_creator", always)
    refused = _delete(client, account, current_password=PASSWORD)

    assert refused.status_code == 409, refused.text
    assert "vector stores" in refused.json()["detail"]
    assert "telemetry" not in refused.json()["detail"]
    assert _identity_exists(db_session_factory, account.identity_id)


def test_a_deletion_clears_the_person_from_the_records_of_their_forgotten_stores(
    client: TestClient, db_session_factory: Callable[[], Session], tmp_file_store: None
) -> None:
    """Left there, a user an operator later created under the same id would be shown them."""
    account = _add_account(db_session_factory)
    session = db_session_factory()
    try:
        records = [
            ForgottenVectorStore(
                workspace_id=account.workspace_id,
                vector_store_id=f"vs_{creator}",
                provider="qdrant",
                collection_names=[],
                forgotten_by="someone",
                created_by=creator,
                visibility="private",
            )
            for creator in (str(account.identity_id), "a-colleague")
        ]
        session.add_all(records)
        session.commit()

        assert _delete(client, account, current_password=PASSWORD).status_code == 204

        session.expire_all()
        assert [(r.created_by, r.visibility) for r in records] == [(None, "private"), ("a-colleague", "private")]
    finally:
        session.close()


def test_a_store_whose_creator_is_deleted_before_it_is_written_is_not_written(
    client: TestClient,
    db_session_factory: Callable[[], Session],
    tmp_file_store: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In an organization that goes on without the account, so nothing but the missing user refuses the store."""
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    owner = _add_account(db_session_factory, email="owner@example.com")
    account = _add_account(db_session_factory, organization_id=owner.organization_id, role="member")
    token = "otari-a-key-of-adas"  # pragma: allowlist secret
    session = db_session_factory()
    try:
        own_key = session.execute(select(APIKey).where(APIKey.user_id == str(account.identity_id))).scalar_one()
        own_key.key_hash = hash_key(token)
        own_key.scopes = ALL_KEY_SCOPES_HELD
        session.commit()
    finally:
        session.close()
    databases = FakeDatabases()
    app = cast(Any, client.app)
    app.dependency_overrides[get_vector_database_opener] = lambda: databases
    record_store = vector_store_service_module.VectorStoreService._record_store
    deleted: list[int] = []

    async def record_after_the_deletion(self: Any, *args: Any) -> Any:
        response = await asyncio.to_thread(_delete, client, account, current_password=PASSWORD)
        deleted.append(response.status_code)
        return await record_store(self, *args)

    try:
        client.cookies.set(SESSION_COOKIE_NAME, owner.session_token)
        connection = {
            "provider": "qdrant",
            "api_base": "https://1.1.1.1:6333",
            "api_key": "qdrant-fake-secret-long-1234",
        }
        connected = client.put(f"{API_ROOT}/workspaces/{account.workspace_id}/vector-database", json=connection)
        assert connected.status_code == 200, connected.text
        client.cookies.clear()
        monkeypatch.setattr(vector_store_service_module.VectorStoreService, "_record_store", record_after_the_deletion)
        body = {"embedding_model": "openai:text-embedding-3-small", "embedding_dimension": 8}
        refused = client.post(f"{API_ROOT}/vector_stores", json=body, headers={API_KEY_HEADER: f"Bearer {token}"})
        assert (refused.status_code, refused.json()) == (401, {"detail": "Invalid API key"})
    finally:
        app.dependency_overrides.pop(get_vector_database_opener, None)

    assert deleted == [204]
    assert databases.state.collections == {}
    session = db_session_factory()
    try:
        assert session.query(VectorStore).count() == 0
    finally:
        session.close()


def test_the_deleted_session_no_longer_authenticates(
    client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    account = _add_account(db_session_factory)
    assert _delete(client, account, current_password=PASSWORD).status_code == 204

    client.cookies.set(SESSION_COOKIE_NAME, account.session_token)
    assert client.get(f"{API_ROOT}/auth/profile").status_code == 401


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ({"confirm_email": "someone@example.com", "current_password": PASSWORD}, "Type the account's email"),
        ({}, "current password is required"),
        ({"current_password": "not-the-password"}, "Current password is incorrect"),
    ],
)
def test_an_unconfirmed_deletion_deletes_nothing(
    client: TestClient, db_session_factory: Callable[[], Session], body: dict[str, str], detail: str
) -> None:
    account = _add_account(db_session_factory)

    response = _delete(client, account, **body)

    assert response.status_code == 400, response.text
    assert detail in response.json()["detail"]
    assert _identity_exists(db_session_factory, account.identity_id)


def test_an_account_without_a_password_confirms_with_its_address_alone(
    client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    account = _add_account(db_session_factory, password=None)

    assert _delete(client, account).status_code == 204
    assert not _identity_exists(db_session_factory, account.identity_id)


def test_the_last_owner_of_an_organization_others_use_is_refused(
    client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    account = _add_account(db_session_factory)
    _add_account(db_session_factory, email="grace@example.com", organization_id=account.organization_id, role="member")

    response = _delete(client, account, current_password=PASSWORD)

    assert response.status_code == 409, response.text
    assert "Ada Lovelace's organization" in response.json()["detail"]
    assert _identity_exists(db_session_factory, account.identity_id)


def test_a_member_leaves_an_organization_others_use_as_it_was(
    client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    owner = _add_account(db_session_factory, email="grace@example.com")
    account = _add_account(db_session_factory, organization_id=owner.organization_id, role="member")

    assert _delete(client, account, current_password=PASSWORD).status_code == 204

    session = db_session_factory()
    try:
        organization = session.get(Organization, owner.organization_id)
        assert organization is not None
        assert organization.name == "Ada Lovelace's organization"
        assert (
            session.query(OrganizationMember)
            .filter(col(OrganizationMember.organization_id) == owner.organization_id)
            .count()
            == 1
        )
        service_key = session.get(APIKey, account.service_key_id)
        assert service_key is not None
        assert service_key.is_active is True
    finally:
        session.close()


def _add_secrets(session_factory: Callable[[], Session], account: Account) -> None:
    """A credential of every kind an organization or its workspaces store, in ``account``'s organization."""
    session = session_factory()
    try:
        session.add_all(
            [
                OrgProviderKey(
                    organization_id=account.organization_id,
                    provider="openai",
                    name="Ada's OpenAI",
                    encrypted_api_key="encrypted",
                    last4="abcd",
                    encrypted_client_args="encrypted-args",
                ),
                ProviderEndpoint(
                    workspace_id=account.workspace_id,
                    name="ada-vllm",
                    provider="openai",
                    api_base="https://vllm.example.com/v1",
                    encrypted_api_key="encrypted",
                    last4="abcd",
                    encrypted_default_params="encrypted-defaults",
                ),
                OrgWebSearchKey(
                    organization_id=account.organization_id,
                    provider="tavily",
                    name="Ada's Tavily",
                    encrypted_api_key="encrypted",
                    last4="abcd",
                    encrypted_options="encrypted-options",
                ),
                WorkspaceMcpServer(
                    organization_id=account.organization_id,
                    workspace_id=account.workspace_id,
                    name="ada-mcp",
                    url="https://mcp.example.com",
                    encrypted_token="encrypted",
                ),
                WorkspaceMcpServer(
                    organization_id=account.organization_id,
                    name="ada-org-mcp",
                    url="https://mcp.example.com",
                    encrypted_token="encrypted",
                ),
                OrganizationGuardrailDefinition(
                    organization_id=account.organization_id,
                    name="ada-check",
                    guardrail_name="pydantic_ai",
                    encrypted_create_secrets="encrypted",
                ),
                OrganizationGuardrail(
                    organization_id=account.organization_id,
                    profile="ada-profile",
                    url="https://guardrails.example.com",
                    encrypted_credential="encrypted",
                    encrypted_validate_kwargs="encrypted-kwargs",
                ),
                OIDCConnection(
                    organization_id=account.organization_id,
                    issuer="https://idp.example.com",
                    resolved_issuer="https://idp.example.com",
                    client_id="ada-client",
                    encrypted_client_secret="encrypted",
                    client_secret_last4="cret",
                    display_name="Ada SSO",
                    discovery_document={},
                    discovered_at=datetime.now(UTC),
                    enabled=True,
                ),
                VectorDatabaseConnection(
                    workspace_id=account.workspace_id,
                    provider="qdrant",
                    api_base="https://qdrant.example.com",
                    encrypted_api_key="encrypted",
                    last4="abcd",
                    # A failed last test: its outcome and error must go.
                    last_probe_at=datetime.now(UTC),
                    last_probe_ok=False,
                    last_probe_error="timeout",
                ),
                # A deleted connection's key, kept for removals still waiting.
                VectorStoreRemovalDatabase(
                    workspace_id=account.workspace_id,
                    organization_id=account.organization_id,
                    connection_id=uuid.uuid4(),
                    provider="qdrant",
                    api_base="https://qdrant-old.example.com",
                    encrypted_api_key="encrypted",
                ),
                # One kept for a workspace deleted before the account, which no lookup of its workspaces returns.
                VectorStoreRemovalDatabase(
                    workspace_id=uuid.uuid4(),
                    organization_id=account.organization_id,
                    connection_id=uuid.uuid4(),
                    provider="qdrant",
                    api_base="https://qdrant-gone.example.com",
                    encrypted_api_key="encrypted",
                ),
            ]
        )
        # A second workspace whose last test succeeded: its outcome and the capabilities it found must go too.
        tested = Workspace(organization_id=account.organization_id, name=f"Tested {uuid.uuid4().hex[:8]}")
        session.add(tested)
        session.flush()
        session.add(
            VectorDatabaseConnection(
                workspace_id=tested.id,
                provider="qdrant",
                api_base="https://qdrant-2.example.com",
                encrypted_api_key="encrypted",
                last4="wxyz",
                last_probe_at=datetime.now(UTC),
                last_probe_ok=True,
                capabilities=["delete_by_filter", "hybrid_search"],
            )
        )
        session.commit()
    finally:
        session.close()


def _stored_secrets(session_factory: Callable[[], Session], account: Account) -> list[Any]:
    """Every credential still stored in ``account``'s organization and workspace."""
    session = session_factory()
    try:
        return [
            *session.query(col(OrgProviderKey.encrypted_api_key), col(OrgProviderKey.encrypted_client_args))
            .filter(col(OrgProviderKey.organization_id) == account.organization_id)
            .all(),
            *session.query(ProviderEndpoint.encrypted_api_key, ProviderEndpoint.encrypted_default_params)
            .filter(ProviderEndpoint.workspace_id == account.workspace_id)
            .all(),
            *session.query(OrgWebSearchKey.encrypted_api_key, OrgWebSearchKey.encrypted_options)
            .filter(OrgWebSearchKey.organization_id == account.organization_id)
            .all(),
            *session.query(WorkspaceMcpServer.encrypted_token)
            .filter(WorkspaceMcpServer.organization_id == account.organization_id)
            .all(),
            *session.query(OrganizationGuardrailDefinition.encrypted_create_secrets)
            .filter(OrganizationGuardrailDefinition.organization_id == account.organization_id)
            .all(),
            *session.query(OrganizationGuardrail.encrypted_credential, OrganizationGuardrail.encrypted_validate_kwargs)
            .filter(OrganizationGuardrail.organization_id == account.organization_id)
            .all(),
            *session.query(OIDCConnection.encrypted_client_secret)
            .filter(OIDCConnection.organization_id == account.organization_id)
            .all(),
            *session.query(
                VectorDatabaseConnection.encrypted_api_key,
                VectorDatabaseConnection.last4,
                VectorDatabaseConnection.last_probe_at,
                VectorDatabaseConnection.last_probe_ok,
                VectorDatabaseConnection.last_probe_error,
                VectorDatabaseConnection.capabilities,
            )
            .join(Workspace, col(Workspace.id) == VectorDatabaseConnection.workspace_id)
            .filter(col(Workspace.organization_id) == account.organization_id)
            .all(),
            *session.query(VectorStoreRemovalDatabase.encrypted_api_key)
            .filter(VectorStoreRemovalDatabase.organization_id == account.organization_id)
            .all(),
        ]
    finally:
        session.close()


def test_an_organization_left_to_nobody_loses_its_stored_credentials(
    client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    account = _add_account(db_session_factory)
    _add_secrets(db_session_factory, account)
    unrelated = _add_account(db_session_factory, email="grace@example.com")
    _add_secrets(db_session_factory, unrelated)

    assert _delete(client, account, current_password=PASSWORD).status_code == 204

    assert all(value is None for row in _stored_secrets(db_session_factory, account) for value in row)
    unrelated_secrets = _stored_secrets(db_session_factory, unrelated)
    assert len(unrelated_secrets) == 12
    assert all(row[0] is not None for row in unrelated_secrets)
    session = db_session_factory()
    try:
        assert (
            session.query(OIDCConnection).filter(OIDCConnection.organization_id == account.organization_id).count() == 0
        )
        # Kept, with no token: the workspace's own server and the organization's.
        servers = (
            session.query(WorkspaceMcpServer.encrypted_token)
            .filter(WorkspaceMcpServer.organization_id == account.organization_id)
            .all()
        )
        assert [token for (token,) in servers] == [None, None]
        # Both kept, with no key and no saved test result: a workspace's stores are still recorded on it.
        connections = (
            session.query(VectorDatabaseConnection)
            .join(Workspace, col(Workspace.id) == VectorDatabaseConnection.workspace_id)
            .filter(col(Workspace.organization_id) == account.organization_id)
            .all()
        )
        assert len(connections) == 2
        for connection in connections:
            assert (connection.last_probe_at, connection.last_probe_ok, connection.last_probe_error) == (
                None,
                None,
                None,
            )
            assert connection.capabilities is None
    finally:
        session.close()


def _signed_in_as(
    session_factory: Callable[[], Session], account: Account, server_id: uuid.UUID, *, shared: bool
) -> str:
    """Sign ``account``'s service owner in to ``server_id``, alone or for everyone, and return its billing id."""
    session = session_factory()
    try:
        service_key = session.get(APIKey, account.service_key_id)
        assert service_key is not None
        user_id = service_key.user_id
        assert user_id is not None
        if shared:
            session.add(
                McpSharedConnection(
                    server_id=server_id,
                    connected_by=account.identity_id,
                    encrypted_access_token="encrypted",
                    encrypted_refresh_token="encrypted",
                    client_id="ada-client",
                    client_auth_method="client_secret_post",
                    token_endpoint="https://auth.example.com/token",
                    server_url="https://mcp.example.com",
                )
            )
        else:
            session.add(
                McpUserConnection(
                    server_id=server_id,
                    user_id=user_id,
                    encrypted_access_token="encrypted",
                    encrypted_refresh_token="encrypted",
                    client_id="ada-client",
                    client_auth_method="client_secret_post",
                    token_endpoint="https://auth.example.com/token",
                    server_url="https://mcp.example.com",
                )
            )
        session.commit()
        return user_id
    finally:
        session.close()


def test_an_organization_left_to_nobody_forgets_its_mcp_sign_ins(
    client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    account = _add_account(db_session_factory)
    _add_secrets(db_session_factory, account)
    unrelated = _add_account(db_session_factory, email="grace@example.com")
    session = db_session_factory()
    try:
        released = session.query(WorkspaceMcpServer).filter(WorkspaceMcpServer.name == "ada-mcp").one()
        released.oauth_client = {"client_id": "ada-client", "encrypted_secret": "encrypted"}
        released.oauth_client_issuer = "https://auth.example.com"
        released.oauth_client_token_endpoint = "https://auth.example.com/token"
        released.oauth_client_revocation_endpoint = "https://auth.example.com/revoke"
        released_id = released.id
        kept = WorkspaceMcpServer(
            organization_id=unrelated.organization_id,
            name="grace-mcp",
            url="https://mcp.example.com",
            encrypted_token="encrypted",
        )
        session.add(kept)
        session.commit()
        kept_id = kept.id
    finally:
        session.close()
    # Signed in by someone else than the account being deleted, so no cascade reaches them.
    released_user = _signed_in_as(db_session_factory, account, released_id, shared=False)
    unrelated_user = _signed_in_as(db_session_factory, unrelated, kept_id, shared=False)
    _signed_in_as(db_session_factory, account, released_id, shared=True)
    _signed_in_as(db_session_factory, unrelated, kept_id, shared=True)

    assert _delete(client, account, current_password=PASSWORD).status_code == 204

    session = db_session_factory()
    try:
        released_server = session.get(WorkspaceMcpServer, released_id)
        assert released_server is not None
        assert released_server.oauth_client is None
        assert released_server.oauth_client_issuer is None
        assert released_server.oauth_client_token_endpoint is None
        assert released_server.oauth_client_revocation_endpoint is None
        assert session.query(McpUserConnection).filter(McpUserConnection.server_id == released_id).count() == 0
        assert session.query(McpSharedConnection).filter(McpSharedConnection.server_id == released_id).count() == 0
        # The other organization's server keeps what it held.
        assert session.get(BillingUser, unrelated_user) is not None
        assert (
            session.query(McpUserConnection)
            .filter(McpUserConnection.server_id == kept_id, McpUserConnection.user_id == unrelated_user)
            .count()
            == 1
        )
        assert session.query(McpSharedConnection).filter(McpSharedConnection.server_id == kept_id).count() == 1
        # Deleted, but after this: no cascade took the other user's connection with it.
        assert session.get(BillingUser, released_user) is not None
    finally:
        session.close()


def test_an_organization_others_use_keeps_its_stored_credentials(
    client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    owner = _add_account(db_session_factory, email="grace@example.com")
    account = _add_account(db_session_factory, organization_id=owner.organization_id, role="member")
    _add_secrets(db_session_factory, owner)

    assert _delete(client, account, current_password=PASSWORD).status_code == 204

    secrets = _stored_secrets(db_session_factory, owner)
    assert len(secrets) == 12
    assert all(row[0] is not None for row in secrets)


def _invite(session_factory: Callable[[], Session], organization_id: uuid.UUID, email: str) -> uuid.UUID:
    session = session_factory()
    try:
        now = datetime.now(UTC)
        invitation = OrganizationInvitation(
            organization_id=organization_id,
            email=email,
            role="member",
            token_hash=uuid.uuid4().hex,
            expires_at=now + timedelta(days=7),
            send_count=1,
            last_send_requested_at=now,
        )
        session.add(invitation)
        session.commit()
        return invitation.id
    finally:
        session.close()


def test_invitations_to_the_deleted_address_are_withdrawn_everywhere(
    client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    other = _add_account(db_session_factory, email="grace@example.com")
    account = _add_account(db_session_factory)
    to_account = _invite(db_session_factory, other.organization_id, EMAIL)
    to_someone_else = _invite(db_session_factory, other.organization_id, "linus@example.com")

    assert _delete(client, account, current_password=PASSWORD).status_code == 204

    session = db_session_factory()
    try:
        assert session.get(OrganizationInvitation, to_account) is None
        assert session.get(OrganizationInvitation, to_someone_else) is not None
    finally:
        session.close()


def test_the_bootstrap_operator_cannot_delete_its_account(
    client: TestClient, master_key_header: dict[str, str]
) -> None:
    response = client.request(
        "DELETE", f"{API_ROOT}/auth/account", headers=master_key_header, json={"confirm_email": "operator@example.com"}
    )

    assert response.status_code == 400, response.text
    assert "bootstrap operator" in response.json()["detail"]


class _AddsEndUserOnFirstPurge:
    """A telemetry store that records whom it purges, and lets a service key name a new end user during the first."""

    def __init__(self, session_factory: Callable[[], Session], owner_id: str) -> None:
        self._session_factory = session_factory
        self._owner_id = owner_id
        self.late_id: str | None = None
        self.purged: list[str] = []
        self.late_existed_when_purged: bool | None = None

    async def purge_user(self, *, user_id: str) -> None:
        self.purged.append(user_id)
        if user_id == self.late_id:
            self.late_existed_when_purged = await asyncio.to_thread(self._exists, user_id)
        if self.late_id is None:
            self.late_id = str(uuid.uuid4())
            # On a thread of its own: the test's session is synchronous and this runs on the app's event loop.
            await asyncio.to_thread(self._add_end_user, self.late_id)

    def _exists(self, user_id: str) -> bool:
        session = self._session_factory()
        try:
            return session.get(BillingUser, user_id) is not None
        finally:
            session.close()

    def _add_end_user(self, user_id: str) -> None:
        session = self._session_factory()
        try:
            session.add(BillingUser(user_id=user_id, parent_user_id=self._owner_id, external_id=f"customer-{user_id}"))
            session.commit()
        finally:
            session.close()


def test_an_end_user_named_during_the_erasure_is_erased_before_it_is_deleted(
    client: TestClient, db_session_factory: Callable[[], Session]
) -> None:
    account = _add_account(db_session_factory)
    telemetry = _AddsEndUserOnFirstPurge(db_session_factory, str(account.identity_id))
    overrides = cast(Any, client.app).dependency_overrides
    overrides[get_telemetry_storage_port] = lambda: telemetry
    try:
        assert _delete(client, account, current_password=PASSWORD).status_code == 204
    finally:
        overrides.pop(get_telemetry_storage_port, None)

    assert telemetry.late_id is not None
    assert telemetry.purged.count(telemetry.late_id) == 1
    assert telemetry.late_existed_when_purged is True
    session = db_session_factory()
    try:
        assert session.get(BillingUser, telemetry.late_id) is None
    finally:
        session.close()


class _AddsEndUserOnEveryPurge(_AddsEndUserOnFirstPurge):
    async def purge_user(self, *, user_id: str) -> None:
        self.late_id = None
        await super().purge_user(user_id=user_id)


def test_a_deletion_that_never_catches_up_with_new_end_users_logs_that_it_gave_up(
    client: TestClient, db_session_factory: Callable[[], Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    account = _add_account(db_session_factory)
    logged: list[str] = []
    monkeypatch.setattr(logger, "error", lambda message, *args: logged.append(message % args))
    overrides = cast(Any, client.app).dependency_overrides
    telemetry = _AddsEndUserOnEveryPurge(db_session_factory, str(account.identity_id))
    overrides[get_telemetry_storage_port] = lambda: telemetry
    try:
        assert _delete(client, account, current_password=PASSWORD).status_code == 500
    finally:
        overrides.pop(get_telemetry_storage_port, None)

    assert logged == ["Account deletion gave up after 3 attempts: new end users kept appearing"]


class _HandsOverDuringPurge:
    """A telemetry store that makes the account being deleted the bootstrap operator while it is purged."""

    def __init__(self, session_factory: Callable[[], Session], identity_id: uuid.UUID) -> None:
        self._session_factory = session_factory
        self._identity_id = identity_id

    async def purge_user(self, *, user_id: str) -> None:
        # On a thread of its own: the test's session is synchronous and this runs on the app's event loop.
        await asyncio.to_thread(self._mark)

    def _mark(self) -> None:
        session = self._session_factory()
        try:
            marker = session.get(RuntimeSetting, BOOTSTRAP_IDENTITY_KEY)
            assert marker is not None
            marker.value = str(self._identity_id)
            session.commit()
        finally:
            session.close()


def test_an_account_handed_the_bootstrap_role_mid_deletion_is_kept(
    client: TestClient, master_key_header: dict[str, str], db_session_factory: Callable[[], Session]
) -> None:
    """The role can move after the request checked it, so deletion checks again under the account's lock."""
    assert client.get(f"{API_ROOT}/organizations/me", headers=master_key_header).status_code == 200
    account = _add_account(db_session_factory)
    overrides = cast(Any, client.app).dependency_overrides
    overrides[get_telemetry_storage_port] = lambda: _HandsOverDuringPurge(db_session_factory, account.identity_id)
    try:
        response = _delete(client, account, current_password=PASSWORD)
    finally:
        overrides.pop(get_telemetry_storage_port, None)
        client.cookies.clear()

    assert response.status_code == 400, response.text
    assert "bootstrap operator" in response.json()["detail"]
    assert _identity_exists(db_session_factory, account.identity_id)


def _stored_key(session_factory: Callable[[], Session], workspace_id: uuid.UUID) -> str | None:
    session = session_factory()
    try:
        row = (
            session.query(VectorDatabaseConnection)
            .filter(VectorDatabaseConnection.workspace_id == workspace_id)
            .first()
        )
        return None if row is None else row.encrypted_api_key
    finally:
        session.close()


def _put_connection(client: TestClient, account: Account) -> Any:
    client.cookies.set(SESSION_COOKIE_NAME, account.session_token)
    return client.put(
        f"{API_ROOT}/workspaces/{account.workspace_id}/vector-database",
        json={"provider": "qdrant", "api_base": "https://1.1.1.1:6333", "api_key": "qdrant-fake-secret-long-1234"},
    )


def test_an_account_deleted_while_its_connection_write_looks_up_the_address_stores_no_key(
    client: TestClient, db_session_factory: Callable[[], Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    account = _add_account(db_session_factory)
    deleted: list[int] = []

    async def delete_meanwhile(_api_base: str) -> None:
        # The deletion commits while the write is out on its address lookup, between its check and its write.
        response = await asyncio.to_thread(_delete, client, account, current_password=PASSWORD)
        deleted.append(response.status_code)

    monkeypatch.setattr(vector_store_service_module, "validate_retrieval_target", delete_meanwhile)
    written = _put_connection(client, account)

    assert deleted == [204]
    assert written.status_code in (401, 403, 404), written.text
    assert _stored_key(db_session_factory, account.workspace_id) is None


def test_a_connection_write_that_holds_the_locks_first_is_cleared_by_the_deletion_waiting_on_it(
    client: TestClient, db_session_factory: Callable[[], Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTARI_SECRET_KEY", generate_secret_key())
    account = _add_account(db_session_factory)
    deletion: list[threading.Thread] = []
    deleted: list[int] = []
    locked = vector_store_repositories_module.VectorDatabaseConnectionRepository.for_workspace_locked

    def delete() -> None:
        deleted.append(_delete(client, account, current_password=PASSWORD).status_code)

    async def start_the_deletion_inside_the_write(self: Any, workspace_id: uuid.UUID) -> Any:
        # The write holds the organization, identity and workspace now: the deletion starts, and the write
        # goes on only once the deletion is blocked on one of those locks.
        if not deletion:
            thread = threading.Thread(target=delete)
            deletion.append(thread)
            thread.start()
            await until_a_session_waits_on_a_lock(db_session_factory)
            await asyncio.sleep(0.2)
            assert lock_waiters(db_session_factory) == 1
            assert not deleted
        return await locked(self, workspace_id)

    monkeypatch.setattr(
        vector_store_repositories_module.VectorDatabaseConnectionRepository,
        "for_workspace_locked",
        start_the_deletion_inside_the_write,
    )
    written = _put_connection(client, account)
    deletion[0].join(30)

    assert written.status_code == 200, written.text
    assert deleted == [204]
    assert not _identity_exists(db_session_factory, account.identity_id)
    assert _stored_key(db_session_factory, account.workspace_id) is None


class _FailsToPurge:
    async def purge_user(self, *, user_id: str) -> None:
        raise RuntimeError("telemetry store is down")


def test_an_erasure_that_fails_says_the_account_was_kept(
    client: TestClient, tmp_file_store: None, db_session_factory: Callable[[], Session]
) -> None:
    account = _add_account(db_session_factory)
    client.cookies.set(SESSION_COOKIE_NAME, account.session_token)
    overrides = cast(Any, client.app).dependency_overrides
    overrides[get_telemetry_storage_port] = _FailsToPurge
    try:
        response = _delete(client, account, current_password=PASSWORD)
    finally:
        overrides.pop(get_telemetry_storage_port, None)

    assert response.status_code == 500, response.text
    assert "the account was not deleted. Try again." in response.json()["detail"]
    session = db_session_factory()
    try:
        assert session.get(User, account.identity_id) is not None
    finally:
        session.close()

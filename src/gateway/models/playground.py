"""No table here is on the request path. Rows key on ``user.id`` (not the soft-deleted
``users.user_id``) and CASCADE from ``user.id`` and ``workspace.id``.
"""

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from sqlalchemy import JSON, Column, Index, Text, UniqueConstraint
from sqlmodel import Field, SQLModel

from gateway.models.base import CreatedAtMixin, PrimaryKeyMixin, UpdatedAtMixin

# Each ceiling is enforced at the request schema (422 naming the field) and matches the column
# widths.
MAX_CONVERSATION_TITLE_LENGTH = 200
MAX_MESSAGE_CONTENT_LENGTH = 200_000
MAX_MESSAGES_PER_CONVERSATION = 400
MAX_MODEL_KEY_LENGTH = 512
MAX_COMPARISON_TEXT_LENGTH = 200_000
MAX_ATTACHMENTS_PER_MESSAGE = 10
MAX_FILE_ID_LENGTH = 64
MAX_FILENAME_LENGTH = 255

# Past this the oldest are pruned to make room rather than refusing a save. The list endpoints page
# at the same number.
MAX_SAVED_CONVERSATIONS = 100
MAX_SAVED_COMPARISONS = 100
MAX_FAVORITE_MODELS = 50

ChatRole = Literal["user", "assistant"]
ComparisonPreference = Literal["model_a", "model_b", "tie"]


class PlaygroundConsentPublic(SQLModel):
    """What this identity has agreed the Playground may store.

    Two flags rather than one, matching what the page asks for at the moment it
    asks: saving a transcript and recording a model preference are different
    disclosures (the second stores *both* models' full answers), and the old
    page asked about each separately at the point of use. An identity with no
    stored row reads back as both false.
    """

    store_conversations: bool = False
    store_comparisons: bool = False


class PlaygroundConsentUpdate(SQLModel):
    """A partial update: an omitted flag is left as it was.

    Tri-state on purpose. The page grants one flag at a time, just in time, so a
    request that carried both would silently re-assert the other, which is the
    wrong direction for a consent record to move on its own.
    """

    store_conversations: bool | None = None
    store_comparisons: bool | None = None


class PlaygroundConsent(CreatedAtMixin, UpdatedAtMixin, table=True):
    """Not per workspace, because the disclosure is about what the deployment stores about the
    person.
    """

    __tablename__ = "playground_consent"

    user_id: uuid.UUID = Field(foreign_key="user.id", ondelete="CASCADE", primary_key=True)
    store_conversations: bool = Field(default=False, nullable=False)
    store_comparisons: bool = Field(default=False, nullable=False)

    def to_public(self) -> PlaygroundConsentPublic:
        return PlaygroundConsentPublic(
            store_conversations=self.store_conversations,
            store_comparisons=self.store_comparisons,
        )


class PlaygroundAttachment(SQLModel):
    """A file one turn sent, as the page draws its chip and sends it again.

    A record of the attachment rather than a reference the gateway keeps alive:
    the file can be deleted after the save, and a resumed turn that sends it
    then does not send its contents.
    """

    file_id: str = Field(max_length=MAX_FILE_ID_LENGTH)
    filename: str = Field(max_length=MAX_FILENAME_LENGTH)
    bytes: int = Field(ge=0)


class PlaygroundMessageCreate(SQLModel):
    """One turn in a transcript being saved."""

    role: ChatRole
    content: str = Field(max_length=MAX_MESSAGE_CONTENT_LENGTH)
    # Chain-of-thought streamed in a field of its own, kept so a resumed transcript does not read as
    # a different answer.
    reasoning: str | None = Field(default=None, max_length=MAX_MESSAGE_CONTENT_LENGTH)
    attachments: list[PlaygroundAttachment] = Field(default_factory=list, max_length=MAX_ATTACHMENTS_PER_MESSAGE)


class PlaygroundConversationCreate(SQLModel):
    """A transcript to save, whole: there is no append-a-turn endpoint.

    The page saves on an explicit click, with the conversation it currently
    shows, so the write is one row plus its turns and a resave is a new
    conversation rather than a mutation of the old one. That is also what keeps
    the ordering column honest: ``position`` is assigned here, from the list's
    own order, and never negotiated with a client over several requests.
    """

    workspace_id: uuid.UUID
    model: str = Field(max_length=MAX_MODEL_KEY_LENGTH)
    title: str = Field(min_length=1, max_length=MAX_CONVERSATION_TITLE_LENGTH)
    messages: list[PlaygroundMessageCreate] = Field(min_length=1, max_length=MAX_MESSAGES_PER_CONVERSATION)


class PlaygroundConversationSummary(SQLModel):
    """A row in the history list: enough to recognize, not the transcript."""

    id: uuid.UUID
    workspace_id: uuid.UUID
    title: str
    model: str
    message_count: int
    created_at: datetime


class PlaygroundConversationsPublic(SQLModel):
    data: list[PlaygroundConversationSummary]


class PlaygroundMessagePublic(SQLModel):
    """One stored turn, in the order it was saved.

    No usage figures, matching what the save accepts: tokens, cost and timing
    describe the request that ran rather than the conversation, and a resumed
    transcript reporting an old request's latency as this session's would be
    lying. The billing record for that request is its ``usage_logs`` row.
    """

    role: str
    content: str
    reasoning: str | None = None
    attachments: list[PlaygroundAttachment] = []


class PlaygroundMessagesPublic(SQLModel):
    data: list[PlaygroundMessagePublic]


class PlaygroundConversation(PrimaryKeyMixin, CreatedAtMixin, UpdatedAtMixin, table=True):
    __tablename__ = "playground_conversation"
    __table_args__ = (
        # The list query's predicate and sort in one index; without the trailing sort column the
        # default ordering is a filesort.
        Index(
            "ix_playground_conversation_owner_recent",
            "user_id",
            "workspace_id",
            "created_at",
        ),
    )

    user_id: uuid.UUID = Field(foreign_key="user.id", ondelete="CASCADE", index=True)
    workspace_id: uuid.UUID = Field(foreign_key="workspace.id", ondelete="CASCADE", index=True)
    title: str = Field(max_length=MAX_CONVERSATION_TITLE_LENGTH)
    # Display only, and not a foreign key: a conversation naming a model the deployment no longer
    # routes to is still worth reading.
    model: str = Field(max_length=MAX_MODEL_KEY_LENGTH)


class PlaygroundMessage(PrimaryKeyMixin, CreatedAtMixin, table=True):
    __tablename__ = "playground_message"
    __table_args__ = (
        # Two turns cannot claim one position. This index is also the read path: every message query
        # is this conversation, in order.
        UniqueConstraint("conversation_id", "position", name="uq_playground_message_conversation_position"),
    )

    conversation_id: uuid.UUID = Field(foreign_key="playground_conversation.id", ondelete="CASCADE", index=True)
    position: int = Field(nullable=False)
    role: str = Field(max_length=16)
    content: str = Field(sa_column=Column(Text, nullable=False))
    reasoning: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    attachments: list[dict[str, Any]] = Field(
        default_factory=list, sa_column=Column(JSON, nullable=False, server_default="[]")
    )


class PlaygroundComparisonCreate(SQLModel):
    """One rated A/B exchange.

    Both answers in full, which is the disclosure the comparison consent flag
    covers: a preference with no answers attached is a datum nobody can later
    check, and the page's own history list shows the question and the two model
    ids from these columns.
    """

    workspace_id: uuid.UUID
    user_question: str = Field(min_length=1, max_length=MAX_COMPARISON_TEXT_LENGTH)
    model_a: str = Field(max_length=MAX_MODEL_KEY_LENGTH)
    model_b: str = Field(max_length=MAX_MODEL_KEY_LENGTH)
    model_a_answer: str = Field(max_length=MAX_COMPARISON_TEXT_LENGTH)
    model_b_answer: str = Field(max_length=MAX_COMPARISON_TEXT_LENGTH)
    preference: ComparisonPreference


class PlaygroundComparisonSummary(SQLModel):
    """A row in the comparison history: the question, the pair, the verdict.

    Deliberately without the two answers. The list shows a dozen rows at once
    and none of them renders an answer body, so sending them would move
    megabytes to draw a few lines of text. There is no detail endpoint either,
    because the page has no screen that reads one back: a comparison is a
    judgment that was recorded, not a transcript to resume.
    """

    id: uuid.UUID
    workspace_id: uuid.UUID
    user_question: str
    model_a: str
    model_b: str
    preference: str
    created_at: datetime


class PlaygroundComparisonsPublic(SQLModel):
    data: list[PlaygroundComparisonSummary]


class PlaygroundComparison(PrimaryKeyMixin, CreatedAtMixin, table=True):
    __tablename__ = "playground_comparison"
    __table_args__ = (
        Index(
            "ix_playground_comparison_owner_recent",
            "user_id",
            "workspace_id",
            "created_at",
        ),
    )

    user_id: uuid.UUID = Field(foreign_key="user.id", ondelete="CASCADE", index=True)
    workspace_id: uuid.UUID = Field(foreign_key="workspace.id", ondelete="CASCADE", index=True)
    user_question: str = Field(sa_column=Column(Text, nullable=False))
    model_a: str = Field(max_length=MAX_MODEL_KEY_LENGTH)
    model_b: str = Field(max_length=MAX_MODEL_KEY_LENGTH)
    model_a_answer: str = Field(sa_column=Column(Text, nullable=False))
    model_b_answer: str = Field(sa_column=Column(Text, nullable=False))
    preference: str = Field(max_length=16)

    def to_summary(self) -> PlaygroundComparisonSummary:
        return PlaygroundComparisonSummary(
            id=self.id,
            workspace_id=self.workspace_id,
            user_question=self.user_question,
            model_a=self.model_a,
            model_b=self.model_b,
            preference=self.preference,
            created_at=self.created_at,
        )


class PlaygroundFavoriteModelsUpdate(SQLModel):
    """The whole pin list, replacing whatever was stored.

    A replace rather than a toggle endpoint, because the client already holds
    the list it is rendering and the order is part of it (a newly pinned model
    leads). Two tabs racing therefore resolve to one of the two lists rather
    than to an interleaving neither of them showed.
    """

    # Refused rather than truncated, because a truncated key can never match a model again.
    model_keys: list[Annotated[str, Field(max_length=MAX_MODEL_KEY_LENGTH)]] = Field(max_length=MAX_FAVORITE_MODELS)


class PlaygroundFavoriteModelsPublic(SQLModel):
    """The pin list, most recently pinned first."""

    model_keys: list[str]


class PlaygroundFavoriteModel(PrimaryKeyMixin, CreatedAtMixin, table=True):
    __tablename__ = "playground_favorite_model"
    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "workspace_id",
            "model_key",
            name="uq_playground_favorite_model_owner_key",
        ),
        # ``position`` carries the order the client sent, so a replace that reorders without adding
        # a row reads back as written.
        Index(
            "ix_playground_favorite_model_owner_position",
            "user_id",
            "workspace_id",
            "position",
        ),
    )

    user_id: uuid.UUID = Field(foreign_key="user.id", ondelete="CASCADE", index=True)
    workspace_id: uuid.UUID = Field(foreign_key="workspace.id", ondelete="CASCADE", index=True)
    model_key: str = Field(max_length=MAX_MODEL_KEY_LENGTH)
    position: int = Field(nullable=False)

"""How an account can still sign in besides a password, for a message that says so."""

from dataclasses import dataclass
from typing import Protocol

from gateway.models.tenancy import User


@dataclass(frozen=True)
class UsableSignIns:
    """The ways in an account holds that this deployment still accepts, a password aside.

    ``providers`` are the stored provider keys (``github``, or an organization connection's key),
    not labels for a reader.
    """

    providers: frozenset[str]
    passkey: bool


class UsableSignInsReader(Protocol):
    """Answers which of an account's sign-in methods other than a password still sign it in.

    The identity domain implements it. NOTE: an implementation reads through the request's Unit of Work, so call
    it before staging any write, or inside a block already open on that Unit of Work.
    """

    async def usable_sign_ins(self, *, user: User) -> UsableSignIns:
        """A provider link counts while its provider is offered here; a passkey while this deployment verifies it."""
        ...

"""``user.email_verified_at`` and ``user.email_proven_at`` are written only by this module."""

from dataclasses import dataclass
from datetime import datetime

from gateway.models.identity import AddressAuthority
from gateway.models.tenancy import User


@dataclass(frozen=True)
class AddressStamp:
    verified_at: datetime
    proven_at: datetime | None


def address_stamp(authority: AddressAuthority, *, now: datetime, verified_at: datetime | None) -> AddressStamp:
    return AddressStamp(
        verified_at=verified_at if verified_at is not None else now,
        proven_at=now if authority.proves_the_holder else None,
    )


def address_values(authority: AddressAuthority, *, now: datetime) -> dict[str, datetime | None]:
    """A proof absent from the result is omitted, not null, so a statement leaves that column as it
    was.
    """
    stamp = address_stamp(authority, now=now, verified_at=None)
    values: dict[str, datetime | None] = {"email_verified_at": stamp.verified_at}
    if stamp.proven_at is not None:
        values["email_proven_at"] = stamp.proven_at
    return values


def record_address(identity: User, *, now: datetime, authority: AddressAuthority) -> None:
    """An authority that does not prove the holder retires an earlier proof; a caller that
    establishes no address must use mark_address_usable.
    """
    stamp = address_stamp(authority, now=now, verified_at=identity.email_verified_at)
    identity.email_verified_at = stamp.verified_at
    identity.email_proven_at = stamp.proven_at


def mark_address_usable(identity: User, *, now: datetime) -> None:
    if identity.email_verified_at is None:
        identity.email_verified_at = now

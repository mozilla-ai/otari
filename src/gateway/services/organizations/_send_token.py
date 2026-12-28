from dataclasses import dataclass
from datetime import datetime

from gateway.core.tokens import generate_shared_token, generate_token, hash_token
from gateway.services.mail import Mailer
from gateway.services.organizations._accept_link import accept_link


@dataclass(frozen=True, kw_only=True)
class Mint:
    """``accept_link`` is set exactly when ``next_send_at`` is not: a handed-back link is never on a
    row with a send due.
    """

    accept_link: str | None
    next_send_at: datetime | None
    token_hash: str


def mint_send(mailer: Mailer, now: datetime) -> Mint:
    can_deliver = mailer.can_deliver_links
    token = generate_token() if can_deliver else generate_shared_token()
    return Mint(
        accept_link=None if can_deliver else accept_link(mailer, token),
        next_send_at=now if can_deliver else None,
        token_hash=hash_token(token),
    )

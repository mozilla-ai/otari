"""An adapter raises ``FeedbackDeliveryError`` when delivery is unconfirmed; the route maps 413, 422
and 429 and anything else to 503.
"""

import uuid
from typing import Protocol


class FeedbackDeliveryPort(Protocol):
    async def deliver(self, *, message: str, reply_to: str | None, sender_id: uuid.UUID | None) -> None:
        """``reply_to`` is the session's own email, present only when the person was shown it;
        ``sender_id`` is ``None`` for the master key.
        """
        ...

"""An empty set means no country is held (gate has no opinion); an adapter that cannot answer raises
:class:`AccountCountryUnavailableError`.
"""

import uuid
from typing import Protocol


class AccountCountryUnavailableError(Exception): ...


class AccountCountryPort(Protocol):
    async def countries(self, *, organization_id: uuid.UUID) -> frozenset[str]: ...

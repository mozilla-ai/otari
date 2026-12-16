from typing import Protocol


class SignupChallengePort(Protocol):
    async def passes(self, token: str | None, *, client_ip: str | None) -> bool:
        """Called before anything about the address is looked up, so a refusal says nothing about
        whether the address has an account.
        """
        ...

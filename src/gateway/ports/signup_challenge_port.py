"""Whether a signup request proved it came from a person, such as by solving a CAPTCHA."""

from typing import Protocol


class SignupChallengePort(Protocol):
    """A per-request check on email signup, independent of the address it claims."""

    async def passes(self, token: str | None, *, client_ip: str | None) -> bool:
        """Whether ``token``, the proof the signup page sent, admits this signup.

        ``token`` is ``None`` when the page sent none. ``client_ip`` is the
        address the request came from, as the server sees it, when known.

        NOTE: Called before anything about the address is looked up, so a refusal
        says nothing about whether the address has an account.
        """
        ...

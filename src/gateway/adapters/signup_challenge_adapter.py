"""The core signup challenge asks for no proof."""

from gateway.ports.signup_challenge_port import SignupChallengePort


class NullSignupChallengeAdapter(SignupChallengePort):
    """Admit every signup, with or without a token."""

    async def passes(self, token: str | None, *, client_ip: str | None) -> bool:
        return True

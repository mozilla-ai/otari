from gateway.core.addresses import normalized_address
from gateway.exceptions.feedback_exceptions import AnotherAccountError, UnshareableEmailError
from gateway.rate_limit import RateLimiter

# Each send reaches the team and the intake's limit is shared by everyone behind this gateway's
# address, so one caller must not spend it.
SENDS_PER_WINDOW = 5
WINDOW_SEC = 10 * 60
# The receiver's own cap on ``reply_to``; keep the two together.
MAX_REPLY_TO_LENGTH = 254


def new_feedback_rate_limiter() -> RateLimiter:
    return RateLimiter(SENDS_PER_WINDOW, window_sec=WINDOW_SEC)


class FeedbackService:
    def reply_to(self, shown: str | None, session_email: str | None) -> str | None:
        if shown is None:
            return None
        email = (session_email or "").strip()
        if len(email) > MAX_REPLY_TO_LENGTH or not email.isprintable() or normalized_address(email) is None:
            raise UnshareableEmailError
        if normalized_address(shown) != normalized_address(email):
            raise AnotherAccountError
        return email

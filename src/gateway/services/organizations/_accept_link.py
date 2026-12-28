from gateway.services.mail import Mailer


def accept_link(mailer: Mailer, token: str) -> str:
    return mailer.link(f"/accept-invitation#token={token}")

"""Where the request that made an account came from."""

import ipaddress
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SignupOrigin:
    """The address a signup's request came from and the country the deployment's country source gave it.

    ``client_ip`` is the address as the server saw it and ``country`` an ISO
    3166-1 alpha-2 code, each None where unknown.
    """

    client_ip: str | None = None
    country: str | None = None

    @property
    def stored_ip(self) -> str | None:
        """The address as the account records it, None for one that is no IP address, such as a Unix socket's name."""
        if self.client_ip is None:
            return None
        try:
            return str(ipaddress.ip_address(self.client_ip))
        except ValueError:
            return None

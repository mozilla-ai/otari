"""A claim and a sign-in must normalize a domain identically, or a stored claim never matches or
matches one it should not.
"""

import re

import idna

# Organizations must never claim these: a match would sweep in unrelated strangers, and no DNS proof
# binds them.
PUBLIC_EMAIL_DOMAINS = frozenset(
    {
        "126.com",
        "163.com",
        "aol.com",
        "fastmail.com",
        "gmail.com",
        "gmx.com",
        "gmx.net",
        "googlemail.com",
        "hey.com",
        "hotmail.com",
        "icloud.com",
        "live.com",
        "mac.com",
        "mail.com",
        "me.com",
        "msn.com",
        "outlook.com",
        "pm.me",
        "proton.me",
        "protonmail.com",
        "qq.com",
        "yahoo.co.uk",
        "yahoo.com",
        "yandex.com",
        "ymail.com",
        "zoho.com",
    }
)


def _ascii(domain: str) -> str:
    """Uses IDNA2008, not str.encode("idna"): IDNA2003 folds ß to ss, so two different registrable
    domains would collide.
    """
    try:
        return idna.encode(domain, uts46=True, transitional=False).decode("ascii")
    except (idna.IDNAError, UnicodeError):
        return domain


# Stricter than core.addresses on purpose: the stored claim must match the normalizer's output
# exactly on every later sign-in.
_DOMAIN_PATTERN = re.compile(r"^(?=.{1,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$")


def email_domain(email: str) -> str | None:
    """The trailing dot of ``person@example.com.`` is stripped and the domain punycoded so it
    matches what an admin claims.
    """
    if "@" not in email:
        return None
    domain = email.rsplit("@", 1)[1].strip().lower().rstrip(".")
    return _ascii(domain) or None


def normalized_domain(value: str) -> str:
    candidate = value.strip().lower().rstrip(".")
    if "@" in candidate:
        candidate = candidate.rsplit("@", 1)[1]
    return _ascii(candidate)


def is_registrable_domain(domain: str) -> bool:
    return bool(_DOMAIN_PATTERN.match(domain))


def is_public_email_domain(domain: str) -> bool:
    """Every trailing label window is tested, so ``mail.gmail.com`` is refused along with
    ``gmail.com``.
    """
    labels = domain.lower().strip(".").split(".")
    return any(".".join(labels[start:]) in PUBLIC_EMAIL_DOMAINS for start in range(len(labels) - 1))


# Allows a punycoded top-level domain so ``example.рф`` can be blocked; a claim keeps the stricter
# pattern.
_BLOCKABLE_DOMAIN_PATTERN = re.compile(
    r"^(?=.{1,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:[a-z]{2,}|xn--[a-z0-9-]{1,59})$"
)


def blocklist_entry(value: str) -> str | None:
    """A domain entry covers its subdomains and is punycoded so it matches whichever form an address
    arrives in.
    """
    candidate = value.strip().lower().rstrip(".")
    for prefix in ("*.", "@"):
        if candidate.startswith(prefix):
            candidate = candidate.removeprefix(prefix)
            if "@" in candidate:
                return None
            break
    local, at, domain = candidate.rpartition("@")
    try:
        # Strict, unlike ``_ascii``: a label the library refuses (``xn--a-``) could never match an address.
        domain = idna.encode(domain, uts46=True, transitional=False).decode("ascii")
    except (idna.IDNAError, UnicodeError):
        return None
    if not _BLOCKABLE_DOMAIN_PATTERN.match(domain):
        return None
    if not at:
        return domain
    if not local or "@" in local or any(character.isspace() for character in local):
        return None
    return f"{local}@{domain}"


def blocklist_keys(email: str) -> tuple[str, ...]:
    domain = email_domain(email)
    if domain is None:
        return ()
    local = email.rsplit("@", 1)[0].strip().lower()
    labels = domain.split(".")
    return (f"{local}@{domain}", *(".".join(labels[start:]) for start in range(len(labels) - 1)))


__all__ = [
    "PUBLIC_EMAIL_DOMAINS",
    "blocklist_entry",
    "blocklist_keys",
    "email_domain",
    "is_public_email_domain",
    "is_registrable_domain",
    "normalized_domain",
]

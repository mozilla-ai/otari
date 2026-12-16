"""Whether an invitation allows an account for the address somebody claims."""

from typing import Protocol


class SignupInvitePort(Protocol):
    """Whether an invitation token allows an account for the address somebody claims.

    NOTE: One implementation answers for the whole deployment. A build that sends invitations from
    more than one place recognizes all of them here, because binding replaces rather than adds.
    """

    async def allows_an_account(self, token: str, *, claimed_address: str) -> bool:
        """Whether an invitation named by ``token`` allows an account for ``claimed_address``.

        NOTE: An implementation must answer true only for a link this deployment sent to the
        claimed address and to no other. A true answer records the address as proved by that
        mailbox, which is the strongest thing an address can carry. Nothing here confirms
        delivery, so the property a token carries is possession of a secret that was sent to
        that address alone. A false proof puts the account within reach of any organization
        that has proved the address's domain.

        NOTE: There is no weaker answer to give. A link sent to no mailbox allows no account,
        so an implementation that cannot say this link was sent to the claimed address answers
        false.

        NOTE: An implementation must read through the request's own Unit of Work, and must hold
        the invitation it answers true for until that transaction ends. The answer is used in the
        transaction that writes the account, and an unlocked read lets a cancellation commit
        before the write it admitted.

        NOTE: An implementation must compare addresses by ``gateway.core.addresses.same_address``
        and must not normalize further. A looser comparison allows one address and records
        another.
        """
        ...

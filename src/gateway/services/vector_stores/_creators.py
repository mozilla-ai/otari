"""Forgetting who created a vector store or attached a file to one, when that user's account is deleted."""

from collections.abc import Collection

from gateway.repositories.vector_stores import VectorStoreRepositories


class VectorStoreCreators:
    """The users this domain's records name. Runs in the caller's Unit of Work, which it never commits."""

    def __init__(self, repositories: VectorStoreRepositories) -> None:
        self._stores = repositories.stores
        self._files = repositories.files
        self._forgotten = repositories.forgotten
        self._leftovers = repositories.leftovers

    async def forget_creators(self, user_ids: Collection[str], file_ids: Collection[str]) -> None:
        """Stage clearing these users from their stores, which keep their visibility, from the files they attached and
        from the records of stores since forgotten or removed.

        Each store is locked before its attachments: a deletion of the store
        takes it first too, and its cascade reaches them in no order. The stores
        holding ``file_ids``, the users' own files, are locked in the same pass,
        before their removal reaches them: two deletions locking them one by one
        would wait on each other.
        """
        attached_to = set(await self._files.stores_with_files_of(user_ids))
        attached_to.update(store_id for store_id, _ in await self._files.attachments_of(file_ids))
        held = await self._stores.hold_for_creators(user_ids, attached_to)
        await self._stores.clear_creators(held, user_ids)
        await self._files.clear_attached_by(held, user_ids)
        # A worker giving up a removal holds it until it has written the record that replaces it.
        await self._leftovers.clear_creators(user_ids)
        await self._forgotten.clear_creators(user_ids)

    async def has_creator(self, user_ids: Collection[str]) -> bool:
        """Whether a store, an attachment or a forgotten store's record still names one of these users.

        Takes no lock.
        """
        return (
            await self._stores.names_creator(user_ids)
            or bool(await self._files.stores_with_files_of(user_ids))
            or await self._forgotten.names_creator(user_ids)
            or await self._leftovers.names_creator(user_ids)
        )

"""What the live Pinecone tests share: the key's variable, and deleting the indexes they made."""

import os

import httpx

from any_vector.providers.pinecone import API_BASE, API_VERSION

KEY_ENV = "ANY_VECTOR_PINECONE_API_KEY"
LABEL = "anyvector-tests"


def delete_indexes() -> None:
    """The provider never deletes an index, and a project may hold only a few."""
    if not (key := os.environ.get(KEY_ENV)):
        return
    headers = {"Api-Key": key, "X-Pinecone-Api-Version": API_VERSION}
    with httpx.Client(base_url=API_BASE, headers=headers, timeout=60) as client:
        for index in client.get("/indexes").raise_for_status().json()["indexes"]:
            if index["name"].startswith(f"{LABEL}-") and index["status"]["state"] != "Terminating":
                client.delete(f"/indexes/{index['name']}").raise_for_status()

# OpenRouter API fixtures

Hand-built from OpenRouter's OpenAPI document (`GET /key`, `/workspaces`, `/keys`, `/byok` and `/credits`), not
recorded from a live account: no test organization exists yet. Every value is invented, and each `hash` is the
SHA-256 of a made-up string, except `prod-backend`'s, which is the SHA-256 of the regular test token, so a
regular-key import followed by a management-key import finds the key already imported.

`keys_default_page1.json` holds the default workspace's named keys. `tests/_openrouter_support.py` pads that page
with generated `bulk-NNN` keys to exactly 100 rows, OpenRouter's page size, so a reader has to ask for a second
page, which holds three more. It serves them through an `httpx.MockTransport` for the unit and integration tests.

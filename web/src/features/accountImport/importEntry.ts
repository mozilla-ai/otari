/**
 * How a page sends someone to an import, and how the import knows where they
 * came from. The hub lists the sources; a source's dialog is open while the
 * `source` search parameter names it. First run steps aside for the import
 * rather than ending, so the import's way out can hand them back to it.
 */

export const IMPORT_PATH = "/import"

/** The `source` search parameter's value that opens the OpenRouter import. */
export const OPENROUTER_SOURCE = "openrouter"

/** The `from` search parameter's value when first run opened the import. */
export const FROM_FIRST_RUN = "first-run"

/** Where an OpenRouter account creates, and revokes, its management keys. */
export const OPENROUTER_MANAGEMENT_KEYS_URL =
  "https://openrouter.ai/settings/management-keys"

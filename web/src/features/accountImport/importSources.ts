import type { ComponentType } from "react"
import { OPENROUTER_SOURCE } from "./importEntry"
import { OpenRouterImportDialog } from "./OpenRouterImportDialog"

/** What the hub hands a source's import dialog. */
export interface ImportDialogProps {
  /** Closes the dialog: the hub drops `source` from the URL. */
  onClose: () => void
  /** First run opened the import, so its way out can continue setup there. */
  fromFirstRun: boolean
}

/** One place an organization can import from: a row on the hub, and its dialog. */
interface ImportSource {
  /** The `source` search parameter that opens its dialog, and its brand mark's provider id. */
  id: string
  name: string
  /** What moves, in a few words, under the name. */
  summary: string
  Dialog: ComponentType<ImportDialogProps>
}

/** Every source that works today. A source that does not work has no row. */
export const IMPORT_SOURCES: readonly ImportSource[] = [
  {
    id: OPENROUTER_SOURCE,
    name: "OpenRouter",
    summary: "API keys, spend limits and provider keys",
    Dialog: OpenRouterImportDialog,
  },
]

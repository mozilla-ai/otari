import { type RefObject, useState } from "react"
import { FiCopy, FiDownload } from "react-icons/fi"
import type { CreatedImportedKey } from "@/client"
import { Button } from "@/design-system/actions/Button"
import {
  CopyField,
  concealedFingerprint,
} from "@/design-system/actions/CopyField"
import { copyToClipboard } from "@/design-system/helpers/clipboard"
import { formatNumber } from "@/shared/helpers/format"
import { buildEnvFile, ENV_FILE_NAME } from "./envFile"
import { maskedTail } from "./planFormat"

/** Hand the browser a text file to save. */
function download(text: string, fileName: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }))
  const anchor = document.createElement("a")
  anchor.href = url
  anchor.download = fileName
  anchor.click()
  // Revoked on a later task: revoking in the same one can cancel a download
  // the browser has not started yet.
  setTimeout(() => URL.revokeObjectURL(url), 0)
}

/** Which new secrets have been taken off the page, one by one or all at once. */
export interface KeySaves {
  /** Secrets nobody has copied or downloaded yet. */
  unsaved: number
  markCopied: (keyId: string) => void
  markAllCopied: () => void
  markDownloaded: () => void
  isAllCopied: boolean
  isDownloaded: boolean
}

export function useKeySaves(keys: readonly CreatedImportedKey[]): KeySaves {
  const [copiedIds, setCopiedIds] = useState<ReadonlySet<string>>(new Set())
  const [isAllCopied, setIsAllCopied] = useState(false)
  const [isDownloaded, setIsDownloaded] = useState(false)
  return {
    unsaved:
      isAllCopied || isDownloaded
        ? 0
        : keys.filter((key) => !copiedIds.has(key.key_id)).length,
    markCopied: (keyId) =>
      setCopiedIds((current) => new Set(current).add(keyId)),
    markAllCopied: () => setIsAllCopied(true),
    markDownloaded: () => setIsDownloaded(true),
    isAllCopied,
    isDownloaded,
  }
}

/** `2 of 3 saved`: how many secrets are off the page. */
function savedLine(saves: KeySaves, total: number): string {
  return `${formatNumber(total - saves.unsaved)} of ${formatNumber(total)} saved`
}

function KeyRow({
  createdKey,
  onCopied,
}: {
  createdKey: CreatedImportedKey
  onCopied: () => void
}) {
  return (
    <li className="flex flex-col gap-1 border-t border-border py-2 first:border-t-0">
      <CopyField
        label={createdKey.name}
        value={createdKey.secret}
        concealed={concealedFingerprint(
          createdKey.key_prefix ?? undefined,
          createdKey.key_suffix ?? undefined,
        )}
        onCopy={onCopied}
      />
      {createdKey.replaces_label ? (
        <p className="flex flex-wrap items-center gap-2">
          <span className="text-mono-caption text-muted">
            {`replaces ${maskedTail(createdKey.replaces_label)}`}
          </span>
        </p>
      ) : null}
    </li>
  )
}

/**
 * The one moment each new secret is shown: masked, a copy per key, all of
 * them at once as `.env` text or a file, and a count of how many are saved,
 * which is what leaving would lose.
 */
export function ReplacementKeys({
  keys,
  baseUrl,
  primaryItemId,
  saves,
  headingRef,
}: {
  keys: readonly CreatedImportedKey[]
  /** Otari's OpenAI-compatible base URL, for the `.env` file. */
  baseUrl: string
  /** The key `OTARI_API_KEY` names in the `.env` file: the one the test call uses. */
  primaryItemId: string
  saves: KeySaves
  /** Where focus goes back to when the operator stays to save them. */
  headingRef?: RefObject<HTMLHeadingElement | null>
}) {
  const envText = () =>
    buildEnvFile(
      keys.map((key) => ({
        name: key.name,
        secret: key.secret,
        isPrimary: key.item_id === primaryItemId,
      })),
      baseUrl,
    )

  const copyAll = async () => {
    if (!(await copyToClipboard(envText()))) return
    saves.markAllCopied()
  }
  const downloadAll = () => {
    download(envText(), ENV_FILE_NAME)
    saves.markDownloaded()
  }

  // The saving controls sit above the list rather than under it, so they are
  // in view with the first keys however many there are.
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h3 ref={headingRef} tabIndex={-1} className="text-title outline-none">
          Save your keys
        </h3>
        <p aria-live="polite" className="text-caption">
          {savedLine(saves, keys.length)}
        </p>
      </div>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        {keys.length > 1 ? (
          <Button className="min-h-11 md:min-h-9" onPress={copyAll}>
            <FiCopy aria-hidden className="size-4" />
            {saves.isAllCopied ? "Copied" : "Copy all"}
          </Button>
        ) : null}
        <Button className="min-h-11 md:min-h-9" onPress={downloadAll}>
          <FiDownload aria-hidden className="size-4" />
          {saves.isDownloaded ? "Downloaded" : "Download .env"}
        </Button>
        <p className="text-caption">Otari shows them once.</p>
      </div>
      <ul className="flex flex-col border-y border-border">
        {keys.map((key) => (
          <KeyRow
            key={key.key_id}
            createdKey={key}
            onCopied={() => saves.markCopied(key.key_id)}
          />
        ))}
      </ul>
      <p className="text-caption">
        The .env file holds secrets. Keep it out of git.
      </p>
    </div>
  )
}

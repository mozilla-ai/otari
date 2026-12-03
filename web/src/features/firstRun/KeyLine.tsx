import { useState } from "react"
import { Button } from "@/design-system/actions/Button"
import { SNIPPET_KEY_ENV_VAR } from "@/shared/helpers/requestSnippets"

/**
 * The foot of the command when it reads a key this page no longer holds the
 * secret of: which API key the command expects and where it reads it from,
 * and a quiet way to a new one. The new key's consequence is said before the
 * press that makes it, and that press is a second one, because replacing the
 * setup key stops the old one working.
 */
export function KeyLine({
  keySuffix,
  replacesKey,
  isPending,
  onNewKey,
}: {
  keySuffix: string
  /** Whether the new key takes this one's place, so this one stops working. */
  replacesKey: boolean
  isPending: boolean
  onNewKey: () => void
}) {
  const [isConfirming, setIsConfirming] = useState(false)
  // Focus follows the swap both ways, so a keyboard is never left on nothing.
  const [hasConfirmed, setHasConfirmed] = useState(false)
  const ending = <span className="font-mono">••{keySuffix}</span>

  return (
    <div className="border-code-border text-caption text-code-foreground/75 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-t py-1 pr-2 pl-5">
      {isConfirming ? (
        <>
          <p aria-live="polite" className="py-2.5">
            {replacesKey ? (
              <>
                A new API key replaces the one ending {ending}, which stops
                working.
              </>
            ) : (
              <>A new API key is made; the one ending {ending} keeps working.</>
            )}
          </p>
          {/* Under the sentence on the right, where "Use a new API key" was. */}
          <div className="otari-actions flex flex-1 items-center justify-end gap-1">
            <Button
              variant="ghost"
              size="sm"
              onPress={() => {
                setIsConfirming(false)
                setHasConfirmed(true)
              }}
              isDisabled={isPending}
              autoFocus
              className="text-code-foreground/75 hover:text-code-foreground min-h-11 md:min-h-8"
            >
              Keep it
            </Button>
            <Button
              variant="ghost"
              size="sm"
              isPending={isPending}
              onPress={onNewKey}
              className="text-code-foreground min-h-11 underline underline-offset-4 md:min-h-8"
            >
              {replacesKey ? "Replace it" : "Make it"}
            </Button>
          </div>
        </>
      ) : (
        <>
          <p className="py-2.5">
            Reads your API key, the one ending {ending}, from{" "}
            <code className="font-mono">${SNIPPET_KEY_ENV_VAR}</code>.
          </p>
          <div className="otari-actions">
            <Button
              variant="ghost"
              size="sm"
              onPress={() => setIsConfirming(true)}
              autoFocus={hasConfirmed}
              className="text-code-foreground/75 hover:text-code-foreground min-h-11 underline-offset-4 hover:underline md:min-h-8"
            >
              Use a new API key
            </Button>
          </div>
        </>
      )}
    </div>
  )
}

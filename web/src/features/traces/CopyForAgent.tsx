import { Tooltip } from "@heroui/react"
import { useEffect, useRef, useState } from "react"
import { FiCheck, FiCopy } from "react-icons/fi"
import { Button } from "@/design-system/actions/Button"
import { copyToClipboard } from "@/design-system/helpers/clipboard"

export function CopyForAgent({
  text,
  isDisabled = false,
}: {
  text: string
  isDisabled?: boolean
}) {
  const [copied, setCopied] = useState(false)
  const [manual, setManual] = useState<string | null>(null)
  const field = useRef<HTMLTextAreaElement>(null)
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const attempt = useRef(0)
  useEffect(
    () => () => {
      attempt.current++
      clearTimeout(timer.current)
    },
    [],
  )
  useEffect(() => {
    if (manual) {
      field.current?.focus()
      field.current?.select()
    }
  }, [manual])
  async function copy() {
    const current = ++attempt.current
    const ok = await copyToClipboard(text)
    if (attempt.current !== current) return
    clearTimeout(timer.current)
    setCopied(ok)
    setManual(ok ? null : text)
    if (ok) timer.current = setTimeout(() => setCopied(false), 1500)
    else if (manual === text) {
      field.current?.focus()
      field.current?.select()
    }
  }
  const Icon = copied ? FiCheck : FiCopy
  return (
    <>
      <Tooltip.Root isOpen={copied}>
        <Button
          size="sm"
          isDisabled={isDisabled}
          aria-label="Copy this error for your coding agent"
          className="shrink-0 pointer-coarse:min-h-11"
          onPress={copy}
        >
          <Icon aria-hidden className="size-3.5" />
          Copy for your agent
        </Button>
        <Tooltip.Content placement="top" showArrow>
          Copied. Paste it into your coding agent.
        </Tooltip.Content>
      </Tooltip.Root>
      <span className="sr-only" aria-live="polite">
        {copied ? "Copied this error for your coding agent." : ""}
      </span>
      {manual && (
        <label className="order-last flex w-full flex-col gap-1 text-caption">
          Copy blocked. The text is selected below: press Ctrl/Cmd-C.
          <textarea
            ref={field}
            readOnly
            rows={5}
            value={manual}
            className="w-full rounded-lg border border-border bg-surface p-2 font-mono text-base text-foreground focus-visible:otari-focus-ring md:text-sm"
          />
        </label>
      )}
    </>
  )
}

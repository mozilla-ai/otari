import { Button } from "@heroui/react"
import type { ReactNode } from "react"
import { useState } from "react"
import { useConfirmationFocus } from "@/design-system/hooks/useConfirmationFocus"

/**
 * Two-click confirm for a destructive action that deletes nothing; a deletion
 * goes through `ConfirmDialog`.
 *
 * Keep the Cancel that appears when armed: armed and resting differ by hue
 * alone, which a red-green deficiency removes, so the Cancel is the only signal
 * those operators get.
 */
export function ConfirmButton({
  children,
  confirmLabel,
  onConfirm,
  isPending,
}: {
  children: ReactNode
  confirmLabel: string
  onConfirm: () => void
  isPending?: boolean
}) {
  const [armed, setArmed] = useState(false)
  const { triggerRef, confirmRef } = useConfirmationFocus(armed)

  if (armed) {
    return (
      <span className="inline-flex items-center gap-1">
        <Button
          ref={confirmRef}
          size="sm"
          variant="danger"
          isDisabled={isPending}
          onPress={onConfirm}
        >
          {confirmLabel}
        </Button>
        <Button
          size="sm"
          variant="ghost"
          isDisabled={isPending}
          onPress={() => setArmed(false)}
        >
          Cancel
        </Button>
      </span>
    )
  }

  return (
    <Button
      ref={triggerRef}
      size="sm"
      variant="ghost"
      onPress={() => setArmed(true)}
    >
      {children}
    </Button>
  )
}

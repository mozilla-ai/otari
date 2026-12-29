import { type ReactNode, use, useState } from "react"
import type { IconType } from "react-icons"
import { useConfirmationFocus } from "@/design-system/hooks/useConfirmationFocus"
import { RowAction, RowMenuContext } from "./RowAction"

export type ConfirmRowActionProps = {
  confirmLabel: string
  onConfirm: () => void
  isPending?: boolean
  /**
   * In a row's menu, hard to undo: the item wears the danger ink, after a
   * rule, and the dialog's confirm is the danger button.
   */
  isDestructive?: boolean
} & (
  | {
      /** The glyph the resting trigger wears. See `RowAction`. */
      icon: IconType
      /** What that glyph means: the trigger's accessible name and tooltip. */
      label: string
      children?: never
    }
  | {
      icon?: never
      label?: never
      children: ReactNode
    }
)

/**
 * Not for a delete, which goes through `ConfirmDialog`. The armed Cancel is
 * load-bearing, as on `ConfirmButton`.
 */
export function ConfirmRowAction({
  confirmLabel,
  onConfirm,
  isPending,
  isDestructive,
  icon,
  label,
  children,
}: ConfirmRowActionProps) {
  const menu = use(RowMenuContext)
  const [armed, setArmed] = useState(false)
  // Cancelling unmounts the focused Cancel button, which has no counterpart at
  // rest, and focus lands on `<body>`: the way out of a destructive action
  // costs a keyboard user their place. Arming does not have that problem, but
  // only by accident, because React reuses the trigger's own node as Confirm;
  // the hook covers both so the accident stops being load-bearing.
  const { triggerRef, confirmRef } = useConfirmationFocus(armed)
  if (menu) {
    const name =
      label ?? (typeof children === "string" ? children : confirmLabel)
    const ask = () =>
      menu({ heading: name, confirmLabel, isDestructive, onConfirm })
    // The ellipsis says a question follows, as on every other menu here.
    return icon ? (
      <RowAction
        icon={icon}
        label={`${name}…`}
        isDisabled={isPending}
        isDestructive={isDestructive}
        onPress={ask}
      />
    ) : (
      <RowAction
        isDisabled={isPending}
        isDestructive={isDestructive}
        onPress={ask}
      >
        {name}…
      </RowAction>
    )
  }
  if (armed) {
    return (
      <>
        <RowAction
          ref={confirmRef}
          isDanger
          isDisabled={isPending}
          onPress={onConfirm}
        >
          {confirmLabel}
        </RowAction>
        <RowAction isDisabled={isPending} onPress={() => setArmed(false)}>
          Cancel
        </RowAction>
      </>
    )
  }
  if (icon) {
    return (
      <RowAction
        ref={triggerRef}
        icon={icon}
        label={label}
        onPress={() => setArmed(true)}
      />
    )
  }
  return (
    <RowAction ref={triggerRef} onPress={() => setArmed(true)}>
      {children}
    </RowAction>
  )
}

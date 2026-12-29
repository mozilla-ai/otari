import { Description, FieldError, Input, Label, TextField } from "@heroui/react"
import { type ReactNode, useRef } from "react"
import { FieldMessages } from "@/design-system/forms/FieldMessages"
import { allowsFieldAutoFocus } from "@/design-system/helpers/autoFocus"

interface FieldProps {
  label: string
  value: string
  onChange: (value: string) => void
  placeholder?: string
  type?: "text" | "datetime-local" | "date" | "time"
  /** The keyboard a phone offers: `"decimal"` for a rate or an amount. */
  inputMode?: "text" | "decimal" | "numeric"
  isRequired?: boolean
  /** Renders the input read-only and dimmed. A caller that cannot write should
      say so on the field rather than only on the button that commits it. */
  isDisabled?: boolean
  description?: ReactNode
  autoFocus?: boolean
  selectOnAutoFocus?: boolean
  /** Marks the input invalid, which is what makes `errorMessage` render. */
  isInvalid?: boolean
  /** Shown under the field and announced with it. Needs `isInvalid` to appear. */
  errorMessage?: string
  /** Holds a caption line open under the field so a message does not move the
      form. Off for a field in a table row or a toolbar, which never speaks. */
  shouldReserveMessage?: boolean
  /** The id of text outside the field that explains it, such as an error a
      control row says once under all of its controls. */
  describedBy?: string
}

// A labeled single-line text input built from HeroUI's TextField primitives.
export function Field({
  label,
  value,
  onChange,
  placeholder,
  type = "text",
  inputMode,
  isRequired,
  isDisabled,
  description,
  autoFocus,
  selectOnAutoFocus,
  isInvalid,
  errorMessage,
  shouldReserveMessage,
  describedBy,
}: FieldProps) {
  const focusOnOpen = autoFocus && allowsFieldAutoFocus()
  const selectOnce = useRef(focusOnOpen && selectOnAutoFocus)
  return (
    <TextField
      value={value}
      onChange={onChange}
      isRequired={isRequired}
      isDisabled={isDisabled}
      isInvalid={isInvalid}
      // `min-w-0` so a flex row can shrink the field below the input's
      // intrinsic width, and `break-words` so a long unbroken label or
      // description wraps rather than widening the page on a phone.
      className="flex min-w-0 max-w-md flex-col gap-1 break-words"
    >
      {/* No manual "*": HeroUI marks a required field's label through CSS
          ([data-required=true] > .label::after), so adding one renders two. */}
      <Label className="text-body">{label}</Label>
      <Input
        type={type}
        inputMode={inputMode}
        placeholder={placeholder}
        aria-describedby={describedBy}
        autoFocus={focusOnOpen}
        onFocus={(event) => {
          if (!selectOnce.current) return
          selectOnce.current = false
          event.currentTarget.select()
        }}
      />
      <FieldMessages shouldReserve={shouldReserveMessage}>
        {description ? (
          // HeroUI's Description renders through the TextField's "description"
          // slot, so it is wired to the input via aria-describedby (a raw span
          // is not). Nesting it in the reserve does not change that: the slot
          // is resolved through context, not through DOM position.
          <Description className="text-muted">{description}</Description>
        ) : null}
        {/* Same reasoning one step further: `FieldError` renders through the
            field's error slot, so the message is announced *on* the input
            rather than sitting somewhere else in the form as a loose
            paragraph. It only renders while the field is invalid, which is why
            `isInvalid` gates it. */}
        {errorMessage ? (
          <FieldError className="text-danger">{errorMessage}</FieldError>
        ) : null}
      </FieldMessages>
    </TextField>
  )
}

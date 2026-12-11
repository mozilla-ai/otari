import { Description, FieldError, Input, Label, TextField } from "@heroui/react"
import { FieldMessages } from "@/design-system/forms/FieldMessages"

// A masked, never-prefilled secret input. Native password masking protects
// Firefox users; self-hosted deployments should use HTTPS to avoid browser
// warnings.
//
// Shared rather than page-local because the dashboard now collects two kinds of
// write-only credential: a provider API key, and an MCP server's bearer token.
// Both are stored encrypted and never read back, so a plain `Field` would show
// the one value on the form whose whole design is that it is never shown, and
// would offer it to a password manager as a login besides. The suppression
// attributes below are what stop that, and they are the reason this is one
// component rather than a `type="password"` flag on `Field`.
export function SecretField({
  value,
  onChange,
  label,
  placeholder,
  description,
  isInvalid,
  errorMessage,
  shouldReserveMessage,
  isDisabled,
  isReadOnly,
  isRequired,
}: {
  value: string
  onChange: (next: string) => void
  label: string
  placeholder?: string
  description?: string
  /** Marks the input invalid, which is what makes `errorMessage` render. */
  isInvalid?: boolean
  /** Shown under the field and announced with it. Needs `isInvalid` to appear. */
  errorMessage?: string
  /** See `Field`: holds one caption line open so a message does not move the
      form. Off for a field in a table row or a toolbar. */
  shouldReserveMessage?: boolean
  /** Renders the input read-only and dimmed, as `Field`'s own does. */
  isDisabled?: boolean
  /** Keeps the value and the focus while the field cannot change, unlike `isDisabled`. */
  isReadOnly?: boolean
  /** Marks the field required, so the label carries the same marker `Field` shows. */
  isRequired?: boolean
}) {
  return (
    <TextField
      value={value}
      onChange={onChange}
      isDisabled={isDisabled}
      isReadOnly={isReadOnly}
      isRequired={isRequired}
      isInvalid={isInvalid}
      className="flex max-w-md flex-col gap-1"
    >
      <Label className="text-body">{label}</Label>
      <Input
        type="password"
        placeholder={placeholder ?? "sk-…"}
        autoComplete="off"
        autoCorrect="off"
        autoCapitalize="off"
        spellCheck={false}
        data-1p-ignore
        data-lpignore="true"
      />
      <FieldMessages shouldReserve={shouldReserveMessage}>
        {description ? (
          <Description className="text-muted">{description}</Description>
        ) : null}
        {/* Same slot wiring `Field` uses: the message is announced on the input
            rather than left loose in the form. The alert is for a reader still
            on the field, who is never told its description changed. */}
        {errorMessage ? (
          <FieldError className="text-danger">
            <span role="alert">{errorMessage}</span>
          </FieldError>
        ) : null}
      </FieldMessages>
    </TextField>
  )
}

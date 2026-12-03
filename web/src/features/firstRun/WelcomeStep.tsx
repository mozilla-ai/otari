import { useState } from "react"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Field } from "@/design-system/forms/Field"
import { allowsFieldAutoFocus } from "@/design-system/helpers/autoFocus"
import { StepHead } from "./StepHead"

/**
 * The operator's first screen: the workspace their API keys and requests live
 * in, named. The field starts on the name the gateway made it with, so
 * Continue alone keeps it.
 */
export function WelcomeStep({
  currentName,
  isPending,
  error,
  onContinue,
}: {
  currentName: string
  isPending: boolean
  error: unknown
  onContinue: (name: string) => void
}) {
  // Untouched until typed in, so a name that arrives after the first render
  // still reaches the field.
  const [typed, setTyped] = useState<string | undefined>(undefined)
  const name = typed ?? currentName
  const trimmed = name.trim()

  return (
    <>
      <StepHead
        title="Welcome to Otari"
        sentence="Name the workspace your API keys and requests live in."
        takesFocus={false}
      />
      <form
        autoComplete="off"
        className="flex w-full flex-col items-center gap-6 pt-6 md:gap-8 md:pt-8"
        onSubmit={(event) => {
          event.preventDefault()
          if (trimmed && !isPending) onContinue(trimmed)
        }}
      >
        <div className="border-border-strong bg-surface flex w-full flex-col border px-4 py-5 md:w-[27.5rem] md:p-6">
          <Field
            label="Workspace name"
            value={name}
            onChange={setTyped}
            autoFocus={allowsFieldAutoFocus()}
            shouldReserveMessage={false}
          />
        </div>
        <ErrorBanner error={error} />
        <Button
          type="submit"
          variant="primary"
          size="lg"
          isPending={isPending}
          isDisabled={!trimmed}
          className="w-full md:w-80"
        >
          Continue
        </Button>
      </form>
    </>
  )
}

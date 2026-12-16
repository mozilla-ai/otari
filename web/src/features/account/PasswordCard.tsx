import { useState } from "react"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Skeleton } from "@/design-system/feedback/Skeleton"
import { Section } from "@/design-system/layout/Section"
import { useOrganizationContext } from "@/shared/api/organizations"

import { PasswordDialog } from "./PasswordDialog"
import {
  canSetPassword,
  passwordAction,
  passwordFormShape,
  passwordSummary,
} from "./passwordForm"

/**
 * The form follows the caller, not `sign_in_methods`, which describes the
 * gateway. The gateway refuses (409) a first password for a provider account.
 * A claim goes through `useRetireMasterKeySignIn`: no invalidation reaches the
 * bootstrap.
 */
export function PasswordCard() {
  const context = useOrganizationContext()
  const caller = context.data?.caller
  const [isOpen, setIsOpen] = useState(false)
  // Bumped on every open and used as the dialog's key, so a draft credential is
  // cleared on the way in rather than left in memory on the way out
  // (`SpendCeilingsCard` is the pattern).
  const [openCount, setOpenCount] = useState(0)
  // What the last successful call did. Neither fact survives it otherwise: the
  // address comes back in the response, and whether that call was the claim
  // cannot be read off the shape afterwards, since claiming is what changes it.
  const [outcome, setOutcome] = useState<{
    email: string
    isClaimed: boolean
  }>()

  const shape = caller ? passwordFormShape(caller) : undefined

  return (
    <Section
      aria-labelledby="account-password-title"
      className="border-t border-border pt-6 pb-5"
      contentClassName="flex flex-col gap-4"
    >
      <h2 id="account-password-title" className="text-title">
        Dashboard password
      </h2>

      {context.isPending && !context.data ? (
        <Skeleton
          className="h-20 w-full max-w-md"
          ariaLabel="Loading your sign-in details"
        />
      ) : !shape ? (
        // No guessed form. Which reading applies is a fact about
        // the signed-in identity, and a form built on the wrong guess is what
        // this card was fixing: the change form asks for a password an OAuth
        // sign-in never had, and the claim form's address is refused for
        // anybody who already holds one.
        <>
          <p className="max-w-3xl text-sm text-muted">
            Who is signed in could not be read, so there is nothing here to
            change yet.
          </p>
          <ErrorBanner error={context.error} />
        </>
      ) : (
        <>
          <p className="max-w-3xl text-sm text-muted">
            {passwordSummary(shape)}
          </p>

          {outcome ? (
            <p
              role="status"
              aria-live="polite"
              className="max-w-3xl text-sm text-success"
            >
              {outcome.isClaimed
                ? `Saved. Sign in as ${outcome.email} from now on: the master key no longer signs in to this dashboard, and it stays the credential for the management API.`
                : `Saved. Your other sessions have ended; sign in as ${outcome.email} next time.`}
            </p>
          ) : null}

          {canSetPassword(shape) ? (
            <>
              <div>
                <Button
                  variant="primary"
                  onPress={() => {
                    // The saved line describes a call that is not the one about
                    // to be made, so it goes with the form that replaces it.
                    setOutcome(undefined)
                    setOpenCount((count) => count + 1)
                    setIsOpen(true)
                  }}
                >
                  {passwordAction(shape)}
                </Button>
              </div>

              <PasswordDialog
                key={openCount}
                isOpen={isOpen}
                onOpenChange={setIsOpen}
                shape={shape}
                onSaved={setOutcome}
              />
            </>
          ) : null}
        </>
      )}
    </Section>
  )
}

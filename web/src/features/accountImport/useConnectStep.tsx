import { Spinner } from "@heroui/react"
import { Link } from "@tanstack/react-router"
import { useEffect, useId, useState } from "react"
import type { ImportPlan } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { CopyField } from "@/design-system/actions/CopyField"
import { DialogSection } from "@/design-system/feedback/Dialog"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { Skeleton } from "@/design-system/feedback/Skeleton"
import { SecretField } from "@/design-system/forms/SecretField"
import { DocsLink } from "@/design-system/navigation/DocsLink"
import { usePlanOpenRouterImport } from "@/shared/api/accountImport"
import { routeHref } from "@/shared/helpers/appLocation"
import { ImportErrorNotice } from "./ImportErrorNotice"
import {
  IMPORT_PATH,
  OPENROUTER_MANAGEMENT_KEYS_URL,
  OPENROUTER_SOURCE,
} from "./importEntry"
import { describeImportError } from "./importErrors"
import { INLINE_LINK, type StepFace, stepLine } from "./importFace"

/** How long a rate-limited scan waits before its one automatic retry. */
export const RATE_LIMIT_RETRY_SECONDS = 20

export const KEY_FIELD_LABEL = "OpenRouter API key"
export const PREVIEW_LABEL = "Preview import"
export const KEY_HELP =
  "A regular key imports itself. A management key imports every key on the account."
export const TRUST_LINE = "Read-only. Nothing is created yet."

export type ConnectRole = "unknown" | "manager" | "other" | "failed" | "none"

/** Who may import, said in place of the key field to someone who may not. */
function NotManager() {
  const link = `${window.location.origin}${routeHref(
    `${IMPORT_PATH}?source=${OPENROUTER_SOURCE}`,
  )}`
  return (
    <div className="flex flex-col gap-4">
      <InfoBanner>
        Only an owner or admin of this Otari organization can import. Send them
        this link.
      </InfoBanner>
      <CopyField label="Link to this import" value={link} />
    </div>
  )
}

/** The organization could not be read, so whether the caller may import is unknown. */
function RoleUnknown() {
  return (
    <InfoBanner tone="warning">
      Otari couldn't load your organization, so it can't tell whether you may
      import. Try again in a moment.
    </InfoBanner>
  )
}

/** The caller belongs to no organization, so there is nowhere to import into. */
function NoOrganization() {
  return (
    <InfoBanner>
      You aren't in an Otari organization yet, so there is nowhere to import
      into. Ask an owner of one to invite you.
    </InfoBanner>
  )
}

/**
 * Connect: one field for an OpenRouter key, read when Preview import is
 * pressed. Its state outlives the step, so Back from Review finds the key
 * still pasted.
 *
 * What follows a press lands below the field (a refusal) or in the frame's
 * status band (the wait, the countdown), so the field never moves under the
 * pointer.
 */
export function useConnectStep({
  workspaceId,
  role,
  onRetryRole,
  isRetryingRole,
  onPlanned,
  onCancel,
}: {
  /** Where the imported keys land; `""` while no workspace is selected. */
  workspaceId: string
  /**
   * Whether the caller may import, once their role is known: `"failed"` when
   * the organization could not be read, `"none"` when they belong to none.
   */
  role: ConnectRole
  /** Reads the organization again, after it failed. */
  onRetryRole: () => void
  isRetryingRole: boolean
  onPlanned: (plan: ImportPlan, token: string) => void
  onCancel: () => void
}): StepFace & {
  /** Drops the pasted key and the scan that carried it, once nothing needs them. */
  forget: () => void
} {
  const [token, setToken] = useState("")
  const [isEmpty, setIsEmpty] = useState(false)
  const [retryIn, setRetryIn] = useState(0)
  // A workspace-scoped key reads less than it seems to, so the plan waits here
  // until the operator says that is enough.
  const [scoped, setScoped] = useState<ImportPlan | undefined>(undefined)
  const plan = usePlanOpenRouterImport()
  const formId = useId()
  const forget = () => {
    setToken("")
    setScoped(undefined)
    plan.reset()
  }
  // Accepted, a scoped plan is the review's: Back finds the key, not the notice.
  const acceptScoped = (scopedPlan: ImportPlan) => {
    setScoped(undefined)
    onPlanned(scopedPlan, token.trim())
  }

  const scan = (isRetry: boolean) => {
    if (workspaceId === "" || plan.isPending) return
    if (token.trim() === "") {
      setIsEmpty(true)
      return
    }
    setScoped(undefined)
    plan.mutate(
      { token: token.trim(), workspace_id: workspaceId },
      {
        onSuccess: (next) => {
          if (next.token.scope === "workspace") setScoped(next)
          else onPlanned(next, token.trim())
        },
        onError: (error) => {
          if (describeImportError(error).kind === "rate_limited" && !isRetry)
            setRetryIn(RATE_LIMIT_RETRY_SECONDS)
        },
      },
    )
  }

  // A countdown to one retry, not a poll: it ticks to zero, scans once, stops.
  // biome-ignore lint/correctness/useExhaustiveDependencies: keyed on the countdown; `scan` reads the key as it is when the count runs out
  useEffect(() => {
    if (retryIn <= 0) return
    const timer = setTimeout(() => {
      setRetryIn(retryIn - 1)
      if (retryIn === 1) scan(true)
    }, 1_000)
    return () => clearTimeout(timer)
  }, [retryIn])
  const isCountingDown = retryIn > 0

  const error =
    plan.isError && !isCountingDown && !plan.isPending ? plan.error : undefined
  const errorCopy = error ? describeImportError(error) : undefined
  // A key OpenRouter refused is the field's own problem, said under it.
  const keyError = isEmpty
    ? "Paste a key first."
    : errorCopy?.kind === "key_rejected"
      ? `${errorCopy.title} ${errorCopy.detail}`
      : ""
  const description = stepLine(1, "Connect")

  if (role !== "manager") {
    return {
      // A dead end for someone who cannot import, so no step count.
      description: "",
      forget,
      body: (
        <DialogSection>
          {role === "unknown" ? (
            <div aria-hidden="true" className="flex flex-col gap-2">
              <Skeleton className="h-4 w-32" />
              <Skeleton className="h-10 w-full" />
            </div>
          ) : role === "failed" ? (
            <RoleUnknown />
          ) : role === "none" ? (
            <NoOrganization />
          ) : (
            <NotManager />
          )}
        </DialogSection>
      ),
      actions:
        role === "unknown" ? undefined : (
          <>
            <Button onPress={onCancel}>Close</Button>
            {role === "failed" ? (
              <Button
                variant="primary"
                onPress={onRetryRole}
                isPending={isRetryingRole}
              >
                Try again
              </Button>
            ) : null}
          </>
        ),
    }
  }

  const body = (
    // `noValidate`: the field marks a refused key invalid, and native
    // validation would then swallow the next press of the same key.
    <form
      id={formId}
      noValidate
      className="flex flex-col"
      onSubmit={(event) => {
        event.preventDefault()
        if (scoped) acceptScoped(scoped)
        else if (!isCountingDown) scan(false)
      }}
    >
      <DialogSection className="gap-3">
        <div className="flex flex-col gap-1">
          <SecretField
            label={KEY_FIELD_LABEL}
            placeholder="sk-or-v1-…"
            value={token}
            onChange={(next) => {
              setToken(next)
              setIsEmpty(false)
              setScoped(undefined)
              // A refusal was about the key as it was.
              plan.reset()
            }}
            // Read-only, not disabled: a disabled field drops the focus, and
            // with it Escape and the refusal it is described by.
            isReadOnly={plan.isPending || isCountingDown}
            isInvalid={keyError !== ""}
            errorMessage={keyError || undefined}
            description={keyError ? undefined : KEY_HELP}
          />

          <p className="text-caption">
            <DocsLink
              href={OPENROUTER_MANAGEMENT_KEYS_URL}
              className="max-md:min-h-11"
            >
              Create a read-only management key
            </DocsLink>
          </p>
        </div>
        {errorCopy?.kind === "key_rejected" ? null : (
          <ImportErrorNotice error={error} />
        )}
        {scoped ? (
          <InfoBanner>
            <div className="flex flex-col gap-3">
              <p>
                <span className="text-emphasis">
                  This key reads one OpenRouter workspace.
                </span>{" "}
                Credits, members and your other workspaces won't be read.
              </p>
              <div>
                <Button
                  size="sm"
                  onPress={() => {
                    setScoped(undefined)
                    setToken("")
                  }}
                >
                  Use another key
                </Button>
              </div>
            </div>
          </InfoBanner>
        ) : null}
        {workspaceId === "" ? (
          <InfoBanner tone="warning">
            <Link to="/workspaces" className={INLINE_LINK}>
              Create a workspace
            </Link>{" "}
            first. The imported keys land in it.
          </InfoBanner>
        ) : null}
      </DialogSection>
    </form>
  )

  const status = isCountingDown ? (
    <div className="flex w-full flex-wrap items-center justify-between gap-3">
      {/* Only the reason is live: a ticking count would be read every second. */}
      <p className="flex items-center gap-2 text-caption">
        <Spinner size="sm" aria-hidden="true" />
        <span role="status">OpenRouter asked us to slow down.</span>
        {`Retrying in ${retryIn}s…`}
      </p>
      <Button
        size="sm"
        onPress={() => {
          setRetryIn(0)
          scan(true)
        }}
      >
        Retry now
      </Button>
    </div>
  ) : plan.isPending ? (
    <p role="status" className="flex items-center gap-2 text-caption">
      <Spinner size="sm" aria-hidden="true" />
      Reading your OpenRouter setup…
    </p>
  ) : undefined

  return {
    description,
    forget,
    body,
    status,
    isScanning: plan.isPending || isCountingDown,
    scanTone: isCountingDown ? "danger" : "accent",
    footerStart: <p className="text-caption">{TRUST_LINE}</p>,
    actions: (
      <>
        <Button onPress={onCancel}>Cancel</Button>
        {scoped ? (
          <Button variant="primary" onPress={() => acceptScoped(scoped)}>
            Preview this workspace
          </Button>
        ) : (
          <Button
            variant="primary"
            onPress={() => scan(false)}
            isPending={plan.isPending}
            isDisabled={workspaceId === "" || isCountingDown}
          >
            {PREVIEW_LABEL}
          </Button>
        )}
      </>
    ),
  }
}

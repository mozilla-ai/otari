import { Spinner } from "@heroui/react"
import { useBlocker, useNavigate } from "@tanstack/react-router"
import { useEffect, useReducer, useRef, useState } from "react"
import { FiAlertTriangle, FiCheckCircle } from "react-icons/fi"
import type { ImportPlan, ImportResult } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { Dialog } from "@/design-system/feedback/Dialog"
import { holdFirstRun, releaseFirstRun } from "@/features/firstRun/resume"
import { canManage } from "@/features/organization/roles"
import {
  useApplyOpenRouterImport,
  usePlanOpenRouterImport,
} from "@/shared/api/accountImport"
import { useRefreshFirstRequestReads } from "@/shared/api/activation"
import { API_ROOT } from "@/shared/api/client"
import {
  isNoOrganizationError,
  useOrganizationContext,
} from "@/shared/api/organizations"
import { resolveSnippetBaseUrl } from "@/shared/helpers/requestSnippets"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useHistoryPopGuard } from "@/shared/hooks/useHistoryPopGuard"
import { type ApplyStep, applySteps } from "./applySteps"
import {
  DoneBody,
  doneTitle,
  isPartial,
  NoTestCall,
  testPlan,
} from "./DoneStep"
import { needsRescan } from "./importErrors"
import { type StepFace, stepLine } from "./importFace"
import type { ImportDialogProps } from "./importSources"
import {
  buildApplyRequest,
  fallbackKeyLabel,
  initialFallback,
  initialSelection,
  type ReviewChoices,
  reviewFooter,
  samePlanContent,
  selectionCounts,
} from "./planSelection"
import { useKeySaves } from "./ReplacementKeys"
import { hasNothingNew, ReviewBody } from "./ReviewStep"
import { TestCallPanel } from "./TestCallPanel"
import { type ConnectRole, useConnectStep } from "./useConnectStep"

export const DIALOG_TITLE = "Import from OpenRouter"

/**
 * Where the import is. The key pasted on Connect lives in Connect's state and
 * here only (no storage, URL or query key), and `done` drops it.
 */
type State =
  | { stage: "connect" }
  | {
      stage: "review"
      plan: ImportPlan
      token: string
      choices: ReviewChoices
      /** A choice was made, so closing asks first. */
      isTouched: boolean
      steps: ApplyStep[]
    }
  | {
      stage: "done"
      plan: ImportPlan
      steps: ApplyStep[]
      result: ImportResult
    }

type Action =
  | {
      type: "planned"
      plan: ImportPlan
      token: string
    }
  | {
      /** A rescan of the review on plan `from`, which a later step discards. */
      type: "rescanned"
      from: string
      plan: ImportPlan
    }
  | { type: "choose"; update: (current: ReviewChoices) => ReviewChoices }
  | { type: "applying"; steps: ApplyStep[] }
  | { type: "applied"; result: ImportResult }
  | { type: "back" }

function review(
  plan: ImportPlan,
  token: string,
  carried: ReviewChoices | undefined,
): State {
  return {
    stage: "review",
    plan,
    token,
    choices: carried ?? {
      selection: initialSelection(plan),
      secrets: {},
      acknowledged: new Set(),
      fallback: initialFallback(plan),
    },
    isTouched: carried !== undefined,
    steps: [],
  }
}

function reducer(state: State, action: Action): State {
  switch (action.type) {
    case "planned":
      return review(action.plan, action.token, undefined)
    case "rescanned":
      // Only onto the review it was asked from, with that review's latest
      // choices, and only where the setup reads exactly as before.
      if (state.stage !== "review" || state.plan.plan_id !== action.from)
        return state
      return review(
        action.plan,
        state.token,
        samePlanContent(state.plan, action.plan) ? state.choices : undefined,
      )
    case "choose":
      return state.stage === "review"
        ? {
            ...state,
            choices: action.update(state.choices),
            isTouched: true,
          }
        : state
    case "applying":
      return state.stage === "review"
        ? { ...state, steps: action.steps }
        : state
    case "applied":
      return state.stage === "review"
        ? {
            stage: "done",
            plan: state.plan,
            steps: state.steps,
            result: action.result,
          }
        : state
    case "back":
      return { stage: "connect" }
  }
}

/**
 * Where a way out goes: the hub, the API keys page, Home, or the history entry
 * the browser's Back or Forward was held from.
 */
type Exit = "close" | "keys" | "home" | "history"

/**
 * What leaving would lose, which the footer asks about first: a touched
 * review's choices, or secrets Otari cannot show again (the apply's, while it
 * runs, and Done's until each is saved).
 */
type Guard = "discard" | "secrets"

/** The value of one search parameter, however the codec spelled it. */
function searchValue(search: unknown, key: string): string {
  const value = (search as Record<string, unknown> | undefined)?.[key]
  const one = Array.isArray(value) ? value[0] : value
  return typeof one === "string" ? one : ""
}

/**
 * Import from OpenRouter, as one dialog over the import hub: Connect, Review,
 * Done in one frame with a fixed title. Each step fills the frame's slots
 * (`StepFace`); the frame itself never remounts, so the dialog keeps its place
 * and size while the journey moves through it.
 *
 * Nothing is written until Review's primary is pressed. The apply cannot be
 * dismissed while it runs. Every way out (the dialog's own controls, a link,
 * the browser's history) goes through one guard, asked in the footer.
 */
export function OpenRouterImportDialog({
  onClose,
  fromFirstRun,
}: ImportDialogProps) {
  const navigate = useNavigate()
  const { selected, memberships } = useSelectedWorkspace()
  const organization = useOrganizationContext()
  const context = organization.data
  const [state, dispatch] = useReducer(reducer, { stage: "connect" })
  const apply = useApplyOpenRouterImport()
  const rescan = usePlanOpenRouterImport()
  const refreshFirstRun = useRefreshFirstRequestReads()
  const faceRef = useRef<HTMLDivElement>(null)
  const refusalRef = useRef<HTMLDivElement>(null)
  const saveHeadingRef = useRef<HTMLHeadingElement>(null)
  const stayRef = useRef<HTMLButtonElement>(null)
  const [passedModel, setPassedModel] = useState("")
  const [askedExit, setAskedExit] = useState<Exit | undefined>()
  const [isLeaving, setIsLeaving] = useState(false)
  // Set once a way out is confirmed (or needs no confirming), so the
  // navigation it makes is not asked about a second time.
  const released = useRef(false)
  // Where focus was when the guard asked, for when the answer is to stay.
  const askedFrom = useRef<HTMLElement | null>(null)
  // The state as of the last render, for an answer that lands after it moved on.
  const current = useRef(state)
  current.current = state

  const isApplying = state.stage === "review" && apply.isPending
  const result = state.stage === "done" ? state.result : undefined
  const createdKeys = result?.created_keys ?? []
  const saves = useKeySaves(createdKeys)
  const hasUnsaved = result !== undefined && saves.unsaved > 0
  const guard: Guard | undefined =
    isApplying || hasUnsaved
      ? "secrets"
      : state.stage === "review" && state.isTouched
        ? "discard"
        : undefined

  // A way off the dialog this dialog did not start: a link, or a history
  // move the router makes itself. A change of search that keeps the dialog
  // open is not leaving it.
  const blocker = useBlocker({
    shouldBlockFn: ({ current: here, next }) => {
      if (released.current || guard === undefined) return false
      return (
        here.pathname !== next.pathname ||
        searchValue(next.search, "source") !==
          searchValue(here.search, "source")
      )
    },
    enableBeforeUnload: () => !released.current && guard !== undefined,
    withResolver: true,
  })
  const isBlocked = blocker.status === "blocked"
  // The browser's own Back and Forward, held before the router sees them so
  // the address stays on the dialog while it asks.
  useHistoryPopGuard({
    isActive: () => !released.current && guard !== undefined,
    isLeaving: (from, to) =>
      from.pathname !== to.pathname ||
      from.searchParams.get("source") !== to.searchParams.get("source"),
    onHeld: () => {
      if (askedExit === undefined) rememberFocus()
      setAskedExit("history")
    },
  })
  const isAsking = guard !== undefined && (askedExit !== undefined || isBlocked)

  // Nothing left to lose (every key saved), so the question goes too.
  useEffect(() => {
    if (guard !== undefined) return
    setAskedExit(undefined)
    if (blocker.status === "blocked") blocker.reset()
  }, [guard, blocker])

  // The question takes focus on its safe answer, so it is heard and one key
  // press away.
  useEffect(() => {
    if (isAsking) stayRef.current?.focus()
  }, [isAsking])

  const role: ConnectRole =
    context !== undefined
      ? canManage(context)
        ? "manager"
        : "other"
      : isNoOrganizationError(organization.error)
        ? "none"
        : organization.isError
          ? "failed"
          : "unknown"

  /**
   * Out of the dialog. From first run, "Continue setup" hands it back its step
   * and "Open Activity" keeps it away for the session; after an apply, what
   * first run reads is refreshed first, so Home opens on what changed.
   */
  const go = (exit: Exit) => {
    if (isLeaving) return
    released.current = true
    if (exit === "history") {
      // The held pop's entry sits directly behind this one.
      if (state.stage === "done") void refreshFirstRun().catch(() => undefined)
      window.history.back()
      return
    }
    const leave = () => void navigate({ to: exit === "keys" ? "/keys" : "/" })
    if (state.stage === "done" && fromFirstRun && exit === "home") {
      if (passedModel === "") releaseFirstRun(state.plan.workspace_id)
      else holdFirstRun(state.plan.workspace_id)
    }
    if (state.stage !== "done") {
      if (exit === "close") onClose()
      else leave()
      return
    }
    if (exit === "close") {
      void refreshFirstRun().catch(() => undefined)
      onClose()
      return
    }
    setIsLeaving(true)
    void refreshFirstRun()
      .catch(() => undefined)
      .then(() => {
        setIsLeaving(false)
        leave()
      })
  }

  /** Every way out the dialog offers: Escape, the backdrop, close, Cancel, a primary. */
  const requestExit = (exit: Exit) => {
    if (isApplying) return
    if (guard === undefined) {
      go(exit)
      return
    }
    rememberFocus()
    setAskedExit(exit)
  }

  function rememberFocus() {
    askedFrom.current =
      document.activeElement instanceof HTMLElement
        ? document.activeElement
        : null
  }

  const stay = () => {
    setAskedExit(undefined)
    if (isBlocked) blocker.reset()
    requestAnimationFrame(() => {
      if (guard === "secrets" && saveHeadingRef.current) {
        saveHeadingRef.current.focus()
        saveHeadingRef.current.scrollIntoView?.({ block: "center" })
        return
      }
      const back = askedFrom.current
      if (back?.isConnected) back.focus()
      else focusFirst()
    })
  }
  // Not cleared here: the frame is on its way out, and a footer swapped back
  // mid-press would hand the end of this press to whatever sits in its place.
  const leaveAnyway = () => {
    released.current = true
    if (isBlocked) blocker.proceed()
    else if (askedExit) go(askedExit)
  }

  const connect = useConnectStep({
    workspaceId: selected?.workspace_id ?? "",
    role,
    onRetryRole: () => void organization.refetch(),
    isRetryingRole: organization.isFetching,
    onPlanned: (plan, token) => {
      // A refusal or a rescan belongs to the plan it was about.
      apply.reset()
      rescan.reset()
      dispatch({ type: "planned", plan, token })
    },
    onCancel: () => requestExit("close"),
  })

  const onApply = () => {
    if (state.stage !== "review") return
    const { plan, choices } = state
    const request = buildApplyRequest({ plan, ...choices, token: state.token })
    dispatch({
      type: "applying",
      steps: applySteps(
        selectionCounts(
          plan,
          choices.selection,
          request.provider_key_secrets ?? {},
        ),
        request.fallback?.enabled
          ? fallbackKeyLabel(plan, choices.fallback)
          : undefined,
      ),
    })
    apply.mutate(request, {
      onSuccess: (answer) => {
        dispatch({ type: "applied", result: answer })
        // The request held every pasted secret, and the scans the OpenRouter
        // key; the result is in state now and none of them is needed again.
        apply.reset()
        rescan.reset()
        connect.forget()
      },
    })
  }

  /** Reads the same setup again; where it reads as before, the choices stay. */
  const scanAgain = () => {
    if (state.stage !== "review" || rescan.isPending) return
    const from = state.plan.plan_id
    rescan.mutate(
      { token: state.token, workspace_id: state.plan.workspace_id },
      {
        onSuccess: (next) => {
          const now = current.current
          if (now.stage !== "review" || now.plan.plan_id !== from) return
          // The refusal belonged to the plan it refused.
          apply.reset()
          dispatch({ type: "rescanned", from, plan: next })
        },
      },
    )
  }

  let face: StepFace
  if (state.stage === "connect") {
    face = connect
  } else if (state.stage === "review" && !isApplying) {
    const workspaceName =
      memberships.find(
        (membership) => membership.workspace_id === state.plan.workspace_id,
      )?.name ?? ""
    const { selection, secrets, fallback, acknowledged } = state.choices
    const footer = reviewFooter(
      state.plan,
      selection,
      secrets,
      fallback,
      acknowledged,
    )
    const mustRescan = needsRescan(apply.error)
    const viewKeys = hasNothingNew(state.plan) && footer.isEmpty
    const isWarning = footer.tone === "warning" && !mustRescan
    face = {
      description: stepLine(2, "Review"),
      body: (
        <ReviewBody
          key={state.plan.plan_id}
          plan={state.plan}
          choices={state.choices}
          onChoicesChange={(update) => dispatch({ type: "choose", update })}
          workspaceName={workspaceName}
          applyError={apply.error}
          rescanError={rescan.error}
          refusalRef={refusalRef}
        />
      ),
      // The refusal and the headline already say it for these two.
      footerStart:
        mustRescan || viewKeys ? undefined : (
          <p
            className={`flex items-start gap-2 text-caption ${
              isWarning ? "text-warning" : ""
            }`}
          >
            {isWarning ? (
              <FiAlertTriangle
                aria-hidden
                className="mt-0.5 size-3.5 shrink-0"
              />
            ) : null}
            <span>{footer.summary}</span>
          </p>
        ),
      actions: (
        <>
          <Button
            onPress={() => {
              rescan.reset()
              dispatch({ type: "back" })
            }}
          >
            Back
          </Button>
          {mustRescan ? (
            <Button
              variant="primary"
              onPress={scanAgain}
              isPending={rescan.isPending}
            >
              {rescan.isPending ? "Scanning…" : "Scan again"}
            </Button>
          ) : viewKeys ? (
            <Button variant="primary" onPress={() => requestExit("keys")}>
              View API keys
            </Button>
          ) : (
            <Button
              variant="primary"
              onPress={onApply}
              isDisabled={footer.isDisabled}
            >
              {footer.label}
            </Button>
          )}
        </>
      ),
    }
  } else {
    const plan = state.plan
    const testing = result ? testPlan(plan, result) : undefined
    const primaryLabel = fromFirstRun
      ? passedModel !== ""
        ? "Open Activity"
        : "Continue setup"
      : "Done"
    face = {
      description: result ? doneTitle(result) : stepLine(3, "Creating"),
      mark: result ? (
        isPartial(result) ? (
          <FiAlertTriangle
            aria-hidden
            className="mt-1 size-5 shrink-0 text-warning"
          />
        ) : (
          <FiCheckCircle
            aria-hidden
            className="mt-1 size-5 shrink-0 text-success"
          />
        )
      ) : undefined,
      isDismissable: result !== undefined,
      body: (
        <DoneBody
          plan={plan}
          steps={state.steps}
          result={result}
          saves={saves}
          baseUrl={`${resolveSnippetBaseUrl()}${API_ROOT}`}
          testing={testing}
          passedModel={passedModel}
          saveHeadingRef={saveHeadingRef}
        />
      ),
      status: !testing ? (
        <p role="status" className="flex items-center gap-2 text-body">
          <Spinner size="sm" aria-hidden="true" />
          Creating what you chose…
        </p>
      ) : testing.testKey && testing.noTestReason === undefined ? (
        <TestCallPanel
          testKey={testing.testKey}
          model={testing.model}
          openRouterKey={testing.openRouterKey}
          expected={testing.expected}
          onPassed={setPassedModel}
        />
      ) : (
        <NoTestCall
          reason={testing.noTestReason ?? "no_key"}
          model={testing.model}
        />
      ),
      actions: !result ? (
        <Button variant="primary" isPending>
          Creating…
        </Button>
      ) : (
        <>
          <Button onPress={() => requestExit("keys")}>View API keys</Button>
          <Button
            variant="primary"
            onPress={() => requestExit(fromFirstRun ? "home" : "close")}
            isPending={isLeaving}
          >
            {isLeaving ? "Leaving…" : primaryLabel}
          </Button>
        </>
      ),
    }
  }

  if (isAsking) {
    face = {
      ...face,
      footerStart: (
        <p role="alert" className="text-caption text-warning">
          {guard === "discard"
            ? // A refused apply may have written something, so it isn't promised.
              apply.error
              ? "Discard this import?"
              : "Discard this import? Nothing was created."
            : "Leave without saving your keys? Otari can't show them again."}
        </p>
      ),
      // The safe answer takes focus; it sits where the house puts it: the
      // primary last for keys, Keep before Discard for choices, as FormDialog.
      actions:
        guard === "discard" ? (
          <>
            <Button ref={stayRef} onPress={stay}>
              Keep reviewing
            </Button>
            <Button variant="danger" onPress={leaveAnyway}>
              Discard
            </Button>
          </>
        ) : (
          <>
            <Button onPress={leaveAnyway}>Leave anyway</Button>
            <Button ref={stayRef} variant="primary" onPress={stay}>
              Stay and save keys
            </Button>
          </>
        ),
    }
  }

  // Which face is showing: a change resets the body's scroll and moves focus
  // to the new face's first heading (a refusal, a field), so a keyboard or
  // screen reader user lands where the step starts.
  const faceKey =
    state.stage === "connect"
      ? "connect"
      : state.stage === "done"
        ? "done"
        : isApplying
          ? "applying"
          : `review:${state.plan.plan_id}`
  function focusFirst(refused: HTMLElement | null = null) {
    const element = faceRef.current
    const target =
      refused ??
      element?.querySelector<HTMLElement>("[data-focus-first]") ??
      element?.querySelector<HTMLElement>("h3") ??
      element?.querySelector<HTMLElement>("input")
    target?.focus({ preventScroll: true })
  }
  const shownFace = useRef("")
  // biome-ignore lint/correctness/useExhaustiveDependencies: keyed on the face; the refs are read as they are when it changes
  useEffect(() => {
    const before = shownFace.current
    shownFace.current = faceKey
    if (!faceRef.current || before === faceKey) return
    faceRef.current.parentElement?.scrollTo?.({ top: 0 })
    focusFirst(
      before === "applying" && faceKey.startsWith("review")
        ? refusalRef.current
        : null,
    )
  }, [faceKey])

  return (
    <Dialog
      isOpen
      onOpenChange={(isOpen) => {
        if (!isOpen) requestExit("close")
      }}
      title={DIALOG_TITLE}
      description={face.description}
      size="lg"
      mark={face.mark}
      isScanning={face.isScanning}
      scanTone={face.scanTone}
      isDismissable={face.isDismissable ?? true}
      status={face.status}
      footerStart={face.footerStart}
      actions={face.actions}
    >
      <div ref={faceRef} className="flex flex-col">
        {face.body}
      </div>
    </Dialog>
  )
}

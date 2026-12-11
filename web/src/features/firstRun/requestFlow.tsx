/**
 * The part every first-request journey shares: where the request comes from,
 * the command and its key, the wait, "It worked" and the last screen. A
 * journey puts its own screens in front (`FirstRequestPage`'s workspace and
 * credit, the invite's joining screen, the plan's checkout) and hands this
 * hook the step it has reached.
 *
 * Resumes from the server on a reload: the key the activation names (whose
 * secret is gone, so the request step offers to replace it rather than
 * minting another), and the chosen source, which is this browser's own.
 */

import { useNavigate } from "@tanstack/react-router"
import { type ReactNode, useEffect, useRef, useState } from "react"
import {
  FROM_FIRST_RUN,
  IMPORT_PATH,
  OPENROUTER_SOURCE,
} from "@/features/accountImport/importEntry"
import { keyExpirySentence } from "@/features/keys/expiryLimit"
import { setupFailureCopy } from "@/features/onboarding/setupFailureCopy"
import {
  useAcceptAnyUser,
  useDismissActivation,
  useMintSetupKey,
  useWatchedActivation,
} from "@/shared/api/activation"
import { useModels } from "@/shared/api/models"
import { useCliSetupAvailable } from "@/shared/api/oauthApps"
import { useOrganizationContext } from "@/shared/api/organizations"
import { resolveSnippetBaseUrl } from "@/shared/helpers/requestSnippets"
import { TELEMETRY_EVENTS } from "@/shared/telemetry/events"
import { useTelemetry } from "@/shared/telemetry/overlayTelemetry"
import { AgentSetupStep } from "./AgentSetupStep"
import type { CodeLanguage } from "./firstCommand"
import { pickFirstModel } from "./firstModel"
import { LandedStep, type NextStep } from "./LandedStep"
import { NoModelStep } from "./NoModelStep"
import { type PhoneStage, PhoneStep } from "./PhoneStep"
import { remember, remembers } from "./phoneHandoff"
import { type ResumeStep, releaseFirstRun, rememberResumeStep } from "./resume"
import { type CommandKey, SendStep } from "./SendStep"
import { type RequestSource, SourceStep } from "./SourceStep"
import { useHasFinePointer, useIsPhone } from "./useIsPhone"
import { useWorkingOwnKey } from "./workingKey"

/** The request flow's own steps, after whatever a journey puts first. */
export type FlowStep = "source" | "handoff" | "request" | "landed"

/**
 * How a flow handed the dashboard back, when it was not by finishing: "later"
 * for a phone that left it for the session, "aside" for one that went to the
 * Playground and will be offered the flow again on Activity.
 */
export type FinishHow = "later" | "aside"

export type DonePaths = "/" | "/traces" | "/people" | "/keys"

const SOURCE_STORAGE = "otari.firstRequest.source."

function readSource(workspaceId: string): RequestSource | undefined {
  try {
    const stored = window.localStorage.getItem(SOURCE_STORAGE + workspaceId)
    return stored === "agent" || stored === "code" ? stored : undefined
  } catch {
    return undefined
  }
}

function writeSource(
  workspaceId: string,
  source: RequestSource | undefined,
): void {
  try {
    if (source === undefined) {
      window.localStorage.removeItem(SOURCE_STORAGE + workspaceId)
    } else {
      window.localStorage.setItem(SOURCE_STORAGE + workspaceId, source)
    }
  } catch {
    // A browser that keeps nothing asks again after a reload.
  }
}

export function useRequestFlow({
  workspaceId,
  onFinish,
  fixedSource,
}: {
  workspaceId: string
  /** Hands the app back: the flow ended, by any way out. */
  onFinish: (how?: FinishHow) => void
  /** A journey with no fork sends from this source. */
  fixedSource?: RequestSource
}) {
  const navigate = useNavigate()
  const { recordEvent } = useTelemetry()
  const isPhone = useIsPhone()
  const hasFinePointer = useHasFinePointer()
  // What this browser remembers of the phone's part (`phoneHandoff.ts`), read
  // once: a phone that reached the choice before resumes there, and says
  // "Welcome back" the first time in a session.
  const [phoneMemory] = useState(() => ({
    seen: remembers("seen", workspaceId),
    visited: remembers("visit", workspaceId),
  }))
  const [phoneSent, setPhoneSent] = useState(() =>
    remembers("sent", workspaceId),
  )
  const phoneStage: PhoneStage = phoneSent
    ? "sent"
    : phoneMemory.seen && !phoneMemory.visited
      ? "returning"
      : "choose"
  const context = useOrganizationContext().data
  const [isListening, setIsListening] = useState(false)
  const activation = useWatchedActivation(workspaceId, true, isListening)
  const data = activation.data
  const models = useModels(true, workspaceId)
  const mint = useMintSetupKey()
  const hasCli = useCliSetupAvailable()
  const acceptAnyUser = useAcceptAnyUser()
  const dismiss = useDismissActivation()

  const [storedSource, setStoredSource] = useState(() =>
    readSource(workspaceId),
  )
  const source = fixedSource ?? storedSource
  // Whether this visit chose the source, which is what lets the page make a key
  // on arrival; a source restored from storage waits for a press (#3000).
  const [choseHere, setChoseHere] = useState(false)
  const [language, setLanguage] = useState<CodeLanguage>("curl")
  const [copiedAt, setCopiedAt] = useState<number | undefined>(undefined)

  const isActivated = data?.status === "activated"
  const issuedKey = data?.issued_key ?? undefined
  const issuedSuffix = issuedKey?.key_suffix ?? undefined
  // Any key of the caller's own that works counts, so none is minted beside
  // it; a coding tool needs one that accepts its `user`, which is the same
  // read narrowed.
  const ownKey = useWorkingOwnKey(workspaceId, issuedSuffix === undefined)
  const agentKey = useWorkingOwnKey(
    workspaceId,
    issuedSuffix === undefined,
    true,
  )
  const anySuffix = issuedSuffix ?? ownKey.key?.key_suffix ?? undefined
  // The setup key is switched to accept any `user` when minted; one an earlier
  // visit issued is switched again on the agent path (below), and its command
  // waits for that.
  const workingSuffix =
    source === "agent"
      ? issuedSuffix !== undefined
        ? acceptAnyUser.isSuccess
          ? issuedSuffix
          : undefined
        : (agentKey.key?.key_suffix ?? undefined)
      : anySuffix
  // Decided once, so the steps do not change count under the person.
  const [hadWorkingKey, setHadWorkingKey] = useState<boolean | undefined>(
    undefined,
  )
  if (hadWorkingKey === undefined && ownKey.isSettled && data) {
    setHadWorkingKey(anySuffix !== undefined)
  }
  const holdsKey = mint.data !== undefined || anySuffix !== undefined

  const modelList = models.data?.data ?? []
  const picked = pickFirstModel(modelList)

  /** The flow's own step, once a journey's first screens are done. */
  const flowStep: FlowStep = isActivated
    ? "landed"
    : isPhone
      ? "handoff"
      : source === undefined
        ? "source"
        : "request"

  const commandKey: CommandKey = mint.data
    ? {
        kind: "minted",
        key: mint.data.key,
        prefix: mint.data.key_prefix ?? undefined,
        suffix: mint.data.key_suffix ?? undefined,
        expiryNote: keyExpirySentence(
          mint.data.expires_at ?? "",
          context?.max_api_key_lifetime_days ?? 0,
        ),
      }
    : workingSuffix !== undefined
      ? {
          kind: "working",
          suffix: workingSuffix,
          replacesKey: issuedSuffix !== undefined,
        }
      : { kind: "pending" }

  // The flow only celebrates a first request it was present for.
  const wasShown = useRef(false)
  const ended = useRef(false)
  const leave = () => {
    dismiss.mutate(workspaceId, {
      onSuccess: () => {
        if (!ended.current) {
          ended.current = true
          recordEvent(TELEMETRY_EVENTS.ACTIVATION_GUIDE_DISMISSED, {
            workspace_id: workspaceId,
            reason: "skipped",
          })
        }
        onFinish()
        void navigate({ to: "/" })
      },
    })
  }
  const finishAt = (to: DonePaths) => {
    onFinish()
    void navigate({ to })
  }
  /**
   * The phone's ways out. None retires the flow on the server, so the next
   * computer sign-in opens it at the fork. "Later" keeps the app for the rest
   * of this session; the Playground only steps aside, so Activity offers the
   * phone's step again.
   */
  const leaveForNow = () => {
    remember("later", workspaceId)
    onFinish("later")
    void navigate({ to: "/" })
  }
  const openPlayground = () => {
    void navigate({ to: "/playground" }).then(() => onFinish("aside"))
  }
  /**
   * Steps aside for Import from OpenRouter without retiring the flow, and
   * remembers `step` (`resume.ts`). The import's "Continue setup" opens the
   * flow again there, or at the fork once the import connected a provider,
   * and at nothing once its own test call has served a request.
   */
  const importOpenRouter = (step: ResumeStep) => {
    rememberResumeStep(workspaceId, step)
    releaseFirstRun(workspaceId)
    void navigate({
      to: IMPORT_PATH,
      search: { source: OPENROUTER_SOURCE, from: FROM_FIRST_RUN },
    }).then(() => onFinish("aside"))
  }
  const sentToComputer = () => {
    remember("sent", workspaceId)
    setPhoneSent(true)
  }
  const chooseSource = (next: RequestSource | undefined) => {
    writeSource(workspaceId, next)
    setStoredSource(next)
    setChoseHere(next !== undefined)
    setCopiedAt(undefined)
  }

  return {
    workspaceId,
    data,
    isActivated,
    isPhone,
    hasFinePointer,
    phoneStage,
    /** A phone that reached the choice before skips what led to it. */
    phoneResumes: isPhone && phoneMemory.seen,
    leaveForNow,
    openPlayground,
    importOpenRouter,
    sentToComputer,
    context,
    modelList,
    modelsSettled: !models.isPending,
    /** The list answered, again if asked, and holds no model to name. */
    hasNoModel: !models.isPending && !models.isFetching && picked === undefined,
    isCheckingModels: models.isFetching,
    checkModels: () => void models.refetch(),
    picked,
    mint,
    hasCli,
    acceptAnyUser,
    dismiss,
    source,
    fixedSource,
    chooseSource,
    language,
    setLanguage,
    copiedAt,
    setCopiedAt,
    issuedKey,
    anySuffix,
    workingSuffix,
    hadWorkingKey,
    holdsKey,
    commandKey,
    /** A restored source never makes a key by itself; the person presses for it. */
    awaitsPress:
      flowStep === "request" && commandKey.kind === "pending" && !choseHere,
    flowStep,
    ended,
    wasShown,
    leave,
    finishAt,
    choseHere,
    isListening,
    setIsListening,
    finish: onFinish,
  }
}

export type RequestFlow = ReturnType<typeof useRequestFlow>

/**
 * What the flow does as the page moves: polls while a request may land,
 * mints a key on arrival when none works, switches an issued key over for a
 * coding agent, and records the steps. `step` is whatever the page shows,
 * a journey's own included.
 */
export function useRequestFlowEffects(
  flow: RequestFlow,
  { step, isShowing }: { step: string; isShowing: boolean },
) {
  const {
    workspaceId,
    isActivated,
    mint,
    hasCli,
    acceptAnyUser,
    workingSuffix,
    source,
    issuedKey,
    choseHere,
    ended,
    wasShown,
  } = flow
  const { recordEvent } = useTelemetry()
  // The fork listens too: `otari setup` sends its approval tab back to the
  // dashboard, where a browser that never chose a source opens on the fork
  // while the CLI's test request is still on its way.
  const waitsForRequest =
    step === "source" || step === "request" || step === "handoff"
  if (flow.isListening !== waitsForRequest) flow.setIsListening(waitsForRequest)

  // The phone's choice, once shown, is where a later visit resumes.
  const isPhoneChoice = isShowing && step === "handoff"
  useEffect(() => {
    if (!isPhoneChoice) return
    remember("seen", workspaceId)
    remember("visit", workspaceId)
  }, [isPhoneChoice, workspaceId])
  useEffect(() => {
    if (!isShowing || wasShown.current) return
    wasShown.current = true
    recordEvent(TELEMETRY_EVENTS.ACTIVATION_GUIDE_SHOWN, {
      workspace_id: workspaceId,
    })
  }, [isShowing, workspaceId, recordEvent, wasShown])
  useEffect(() => {
    if (!isActivated || !wasShown.current || ended.current) return
    ended.current = true
    recordEvent(TELEMETRY_EVENTS.ACTIVATION_GUIDE_DISMISSED, {
      workspace_id: workspaceId,
      reason: "activated",
    })
  }, [isActivated, workspaceId, recordEvent, ended, wasShown])

  // The request step needs a key: minted on an earlier press, else on
  // arrival, unless one already works. Once per visit.
  const mintedOnArrival = useRef(false)
  const needsKey =
    isShowing &&
    step === "request" &&
    choseHere &&
    !mint.data &&
    workingSuffix === undefined &&
    // An issued key being switched over is not missing.
    !(source === "agent" && issuedKey !== undefined) &&
    // `otari setup` asks for its own key; the key page mints one when chosen.
    !(source === "agent" && hasCli !== false)
  useEffect(() => {
    if (!needsKey || mintedOnArrival.current) return
    mintedOnArrival.current = true
    mint.mutate(workspaceId)
  }, [needsKey, mint, workspaceId])
  // A setup key an earlier visit minted may predate the switch a coding tool
  // needs, and one minted now may have lost it; making it again is harmless.
  const switchedIssued = useRef(false)
  const toSwitch = mint.data
    ? mint.data.switchFailed
      ? mint.data.key_id
      : undefined
    : issuedKey?.key_id
  useEffect(() => {
    if (
      step !== "request" ||
      source !== "agent" ||
      !toSwitch ||
      switchedIssued.current
    ) {
      return
    }
    switchedIssued.current = true
    acceptAnyUser.mutate(toSwitch)
  }, [step, source, toSwitch, acceptAnyUser])

  // Nothing to show: the workspace served a request before this page showed a
  // step, or its reads never settled. The dashboard is handed back rather than
  // leaving the mark alone on a blank page.
  const finishRef = useRef(flow.finish)
  useEffect(() => {
    finishRef.current = flow.finish
  })
  const isStuck = !isShowing
  const alreadyDone = isActivated && !wasShown.current
  useEffect(() => {
    if (alreadyDone) {
      finishRef.current()
      return
    }
    if (!isStuck) return
    const timer = setTimeout(() => finishRef.current("later"), STUCK_MS)
    return () => clearTimeout(timer)
  }, [alreadyDone, isStuck])
}

/** How long a page may have nothing to show before the dashboard comes back. */
const STUCK_MS = 15_000

/** Whether the page is up: ready, and not opening on a request it never saw. */
export function isFlowShowing(flow: RequestFlow, isReady: boolean): boolean {
  return isReady && (!flow.isActivated || flow.wasShown.current)
}

/** The step before the flow's own, so a journey can put its first screens back. */
export function flowBack(
  flow: RequestFlow,
  step: FlowStep,
): "source" | "lead" | undefined {
  if (step === "request") return flow.fixedSource ? "lead" : "source"
  if (step === "source" || step === "handoff") return "lead"
  return undefined
}

/** One of the flow's screens. A journey supplies what differs about the end. */
export function renderFlowStep(
  flow: RequestFlow,
  step: FlowStep,
  {
    next,
    landed,
    playgroundLine = "Chat with any model now.",
  }: {
    next: NextStep[]
    /** What "It worked" says arrived; by path when the journey leaves it out. */
    landed?: string
    /** What the phone's Playground choice says it costs, where that is known. */
    playgroundLine?: string
  },
): ReactNode {
  const { data, source, workspaceId } = flow
  const workspaceName = flow.context?.workspace_memberships?.find(
    (membership) => membership.workspace_id === workspaceId,
  )?.name
  if ((step === "source" || step === "request") && flow.hasNoModel) {
    return (
      <NoModelStep
        workspaceName={workspaceName}
        isChecking={flow.isCheckingModels}
        isLeaving={flow.dismiss.isPending}
        onCheck={flow.checkModels}
        onLater={flow.leave}
      />
    )
  }
  if (step === "source") {
    return (
      <SourceStep
        onChoose={flow.chooseSource}
        onLater={flow.leave}
        isLeaving={flow.dismiss.isPending}
      />
    )
  }
  if (step === "handoff") {
    return (
      <PhoneStep
        stage={flow.phoneStage}
        host={window.location.host}
        email={flow.context?.caller?.email ?? undefined}
        workspaceName={workspaceName}
        playgroundLine={playgroundLine}
        hasFinePointer={flow.hasFinePointer}
        onSent={flow.sentToComputer}
        onPlayground={flow.openPlayground}
        onLater={flow.leaveForNow}
      />
    )
  }
  if (step === "request" && source !== undefined) {
    const failure =
      data?.status === "failed" && data.latest_attempt
        ? setupFailureCopy(data.latest_attempt.error_category)
        : undefined
    if (source === "agent") {
      return (
        <AgentSetupStep
          baseUrl={resolveSnippetBaseUrl()}
          models={flow.modelList}
          commandKey={flow.commandKey}
          copiedAt={flow.copiedAt}
          failure={failure}
          keyError={flow.mint.error ?? flow.acceptAnyUser.error}
          isMinting={flow.mint.isPending}
          awaitsPress={flow.awaitsPress}
          isLeaving={flow.dismiss.isPending}
          onCopied={() => flow.setCopiedAt(Date.now())}
          onMint={() => flow.mint.mutate(workspaceId)}
          onSwitchSource={
            flow.fixedSource ? undefined : () => flow.chooseSource("code")
          }
          onLater={flow.leave}
        />
      )
    }
    return (
      <SendStep
        baseUrl={resolveSnippetBaseUrl()}
        model={flow.picked?.id}
        commandKey={flow.commandKey}
        language={flow.language}
        onLanguageChange={flow.setLanguage}
        copiedAt={flow.copiedAt}
        failure={failure}
        keyError={flow.mint.error ?? flow.acceptAnyUser.error}
        isMinting={flow.mint.isPending}
        awaitsPress={flow.awaitsPress}
        isLeaving={flow.dismiss.isPending}
        onCopied={() => flow.setCopiedAt(Date.now())}
        onMint={() => flow.mint.mutate(workspaceId)}
        onSwitchSource={
          flow.fixedSource ? undefined : () => flow.chooseSource("agent")
        }
        onLater={flow.leave}
      />
    )
  }
  if (step === "landed") {
    return (
      <LandedStep
        workspaceName={workspaceName}
        landed={
          landed ??
          (source === "code" || flow.isPhone
            ? "Your first call"
            : "Your first request")
        }
        attempt={data?.activation_attempt ?? undefined}
        next={next}
        isElsewhere={flow.isPhone}
        onOpen={() => flow.finishAt("/")}
      />
    )
  }
  return null
}

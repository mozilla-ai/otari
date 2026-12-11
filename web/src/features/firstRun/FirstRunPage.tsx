/**
 * The deployment operator's first request, as a page of its own in place of
 * the dashboard: one decision per screen, centred, with dots as the only
 * progress.
 *
 * 1. **Welcome**: names the workspace the gateway made.
 * 2. **Models**: where they come from. Connect otari.ai (the code to approve,
 *    then what arrived), or the operator's own provider key. Skipped when the
 *    gateway already has a provider.
 * 3. onwards: the request flow every journey shares (`requestFlow.tsx`).
 *
 * A phone has no terminal, so it is asked to finish on a computer instead of
 * choosing a source. A reload resumes what the server and this browser know:
 * the fork once a provider exists, and the request steps (the chosen source,
 * the key already issued). The welcome, provider and approval screens are
 * component state and start again at the welcome, except on the way back from
 * Import from OpenRouter, which resumes the step it was opened from
 * (`resume.ts`); a connect code still waiting
 * shows again when the connect screen is reached. The welcome is skipped where
 * the workspace's name is not the operator's to change.
 */

import { useEffect, useState } from "react"
import { FiList, FiTerminal, FiUsers } from "react-icons/fi"
import {
  PLATFORM_PROVIDER_NAME,
  usePlatformConnectFlow,
} from "@/features/providers/PlatformConnect"
import {
  useCreateHostedProvider,
  useHostedModels,
} from "@/shared/api/hostedProviders"
import { useSettings, useUpdateSettings } from "@/shared/api/settings"
import { useUpdateWorkspace, useWorkspaces } from "@/shared/api/workspaces"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useDeployment, useSurfaces } from "@/shared/hooks/useDeployment"
import { ApproveStep } from "./ApproveStep"
import { ConnectedStep } from "./ConnectedStep"
import { CODING_TOOL_GUIDES } from "./codingToolSetup"
import type { NextStep } from "./LandedStep"
import { ModelsStep } from "./ModelsStep"
import { OwnKeyStep } from "./OwnKeyStep"
import { PageFrame, useStepDirection } from "./PageFrame"
import {
  type FinishHow,
  type FlowStep,
  isFlowShowing,
  type RequestFlow,
  renderFlowStep,
  useRequestFlow,
  useRequestFlowEffects,
} from "./requestFlow"
import { forgetResumeStep, readResumeStep } from "./resume"
import { WelcomeStep } from "./WelcomeStep"

type Phase = "welcome" | "models" | "keys" | "connected" | "flow"
type Step = "welcome" | "models" | "keys" | "approve" | "connected" | FlowStep

/** What the dots count: the request and its outcome share the last one. */
type Stage = "welcome" | "models" | "source" | "send"

const STAGE: Record<Step, Stage> = {
  welcome: "welcome",
  models: "models",
  keys: "models",
  approve: "models",
  connected: "models",
  source: "source",
  handoff: "send",
  request: "send",
  landed: "send",
}

/** The name first boot gives the first workspace, which people are admitted to by name. */
const DEFAULT_WORKSPACE_NAME = "Default workspace"

/** What the phone's Playground choice says about what it spends. */
const PLAYGROUND_LINE = "Chat with this gateway's models now."

/** Where to go once the request has landed, by where it came from. */
export function ownerNextSteps(
  flow: RequestFlow,
  workspaceName: string | undefined,
): NextStep[] {
  return [
    // The agent path ran a coding tool for one session, so its next step is
    // keeping it there rather than connecting a tool again.
    ...(flow.source === "agent"
      ? [
          {
            icon: <FiList size={18} />,
            title: "See what your agent did",
            body: "Every call it made, with tokens and cost.",
            onPress: () => flow.finishAt("/traces"),
          },
          {
            icon: <FiTerminal size={18} />,
            title: "Keep your agent on Otari",
            body: "Every session then runs through Otari.",
            onPress: () =>
              window.open(CODING_TOOL_GUIDES, "_blank", "noopener,noreferrer"),
          },
        ]
      : [
          {
            icon: <FiList size={18} />,
            title: "See your request",
            body: "Model, tokens, latency and cost, recorded for every call.",
            onPress: () => flow.finishAt("/traces"),
          },
          {
            icon: <FiTerminal size={18} />,
            title: "Connect your coding tool",
            body: "Claude Code, Codex, OpenCode and more.",
            onPress: () =>
              window.open(CODING_TOOL_GUIDES, "_blank", "noopener,noreferrer"),
          },
        ]),
    {
      icon: <FiUsers size={18} />,
      title: "Invite your team",
      body: `Work in ${workspaceName ?? "this workspace"} together.`,
      onPress: () => flow.finishAt("/people"),
    },
  ]
}

export function FirstRunPage({
  workspaceId,
  hasProvider,
  onFinish,
  onOwnKeysLater,
}: {
  workspaceId: string
  /** Whether the gateway already had a provider when the page opened. */
  hasProvider: boolean
  /** Hands the dashboard back: the flow ended, by any way out. */
  onFinish: (how?: FinishHow) => void
  /** The operator chose to add a provider later, from the own-key screen. */
  onOwnKeysLater: () => void
}) {
  const deployment = useDeployment()
  const hasSurface = useSurfaces()
  const flow = useRequestFlow({ workspaceId, onFinish })
  // The import steps aside rather than ending the page, so its way out can
  // bring the operator back to whatever is left here.
  const importOpenRouter = hasSurface("account_import")
    ? flow.importOpenRouter
    : undefined
  const { selected } = useSelectedWorkspace()
  // Back from the import: where it was left, unless the import connected a
  // provider, which leaves the fork as what is left.
  const [phase, setPhase] = useState<Phase>(() =>
    hasProvider ? "flow" : (readResumeStep(workspaceId) ?? "welcome"),
  )
  useEffect(() => forgetResumeStep(workspaceId), [workspaceId])
  // A workspace is renamed only where that cannot strand someone admitted by
  // name: the organization's only workspace, or one not called the default.
  const workspaces = useWorkspaces()
  const asksName =
    workspaces.data !== undefined &&
    (workspaces.data.length <= 1 || selected?.name !== DEFAULT_WORKSPACE_NAME)
  const connect = usePlatformConnectFlow(() => setPhase("connected"))
  const renameWorkspace = useUpdateWorkspace()
  const createProvider = useCreateHostedProvider()
  const settings = useSettings()
  const updateSettings = useUpdateSettings()
  const connectedModels = useHostedModels(
    PLATFORM_PROVIDER_NAME,
    "",
    "",
    undefined,
    false,
    phase === "connected",
  )
  const workspaceName = selected?.name

  const isReady =
    flow.data !== undefined &&
    flow.hadWorkingKey !== undefined &&
    (hasProvider || !workspaces.isPending)

  const effectivePhase: Phase =
    phase === "welcome" && !asksName ? "models" : phase
  const step: Step =
    effectivePhase === "flow"
      ? flow.flowStep
      : effectivePhase === "models"
        ? connect.state === "pending"
          ? "approve"
          : deployment.platform_connect
            ? "models"
            : "keys"
        : effectivePhase
  const isShowing = isFlowShowing(flow, isReady)
  useRequestFlowEffects(flow, { step, isShowing })
  const { direction, markBack } = useStepDirection(step, isShowing)

  // None from the fork on: the provider is in, which cannot be undone here.
  const back: Step | undefined =
    step === "models"
      ? asksName
        ? "welcome"
        : undefined
      : step === "keys"
        ? deployment.platform_connect
          ? "models"
          : asksName
            ? "welcome"
            : undefined
        : step === "request"
          ? "source"
          : undefined
  const goBack = () => {
    if (back === undefined) return
    markBack()
    // The source is chosen again.
    if (back === "source") flow.chooseSource(undefined)
    else setPhase(back as Phase)
  }

  const stages: Stage[] = [
    ...(asksName ? (["welcome"] as const) : []),
    "models",
    // A phone has no fork: its next step is the last.
    ...(flow.isPhone ? [] : (["source"] as const)),
    "send",
  ]

  // Held across the settings read and the writes, which a mutation's own
  // pending state is not: a second press between them would add it twice.
  const [isAdding, setIsAdding] = useState(false)
  const [addError, setAddError] = useState<unknown>(undefined)
  const [turnedOnPricing, setTurnedOnPricing] = useState(false)
  const addOwnKey = async (key: {
    provider: string
    apiKey: string
    clientArgs: Record<string, unknown> | null
  }) => {
    if (isAdding) return
    setIsAdding(true)
    setAddError(undefined)
    try {
      await addOwnKeyOnce(key)
    } catch (error) {
      setAddError(error)
    } finally {
      setIsAdding(false)
    }
  }
  const addOwnKeyOnce = async (key: {
    provider: string
    apiKey: string
    clientArgs: Record<string, unknown> | null
  }) => {
    // A model with no price is refused while `require_pricing` is on and
    // `default_pricing` is off, which is a fresh gateway's state. The switch
    // goes first because a provider's models are classed when it is added, and
    // is put back if the provider is refused, so a failed add leaves the
    // deployment as it was.
    const read = await settings.refetch()
    if (read.isError || read.data === undefined) {
      throw read.error ?? new Error("The gateway's settings could not be read.")
    }
    const needsPricing =
      read.data.require_pricing === true && read.data.default_pricing === false
    if (needsPricing)
      await updateSettings.mutateAsync({ default_pricing: true })
    try {
      await createProvider.mutateAsync({
        provider: key.provider,
        ...(key.apiKey ? { api_key: key.apiKey } : {}),
        ...(key.clientArgs ? { client_args: key.clientArgs } : {}),
        serves_unlisted_models: false,
        zero_data_retention: false,
      })
    } catch (error) {
      if (needsPricing) {
        await updateSettings
          .mutateAsync({ default_pricing: false })
          .catch(() => undefined)
      }
      throw error
    }
    setTurnedOnPricing(needsPricing)
    setPhase("flow")
  }

  const content =
    step === "welcome" ? (
      <WelcomeStep
        currentName={workspaceName ?? ""}
        isPending={renameWorkspace.isPending}
        error={renameWorkspace.error}
        onContinue={(name) => {
          if (name === workspaceName) {
            setPhase("models")
            return
          }
          renameWorkspace.mutate(
            { id: workspaceId, body: { name } },
            { onSuccess: () => setPhase("models") },
          )
        }}
      />
    ) : step === "models" ? (
      <ModelsStep
        isStarting={connect.isStarting}
        error={connect.error}
        ended={connect.ended}
        onConnect={connect.connect}
        onOwnKeys={() => setPhase("keys")}
        onImportOpenRouter={
          importOpenRouter ? () => importOpenRouter("models") : undefined
        }
      />
    ) : step === "approve" ? (
      <ApproveStep
        userCode={connect.userCode ?? undefined}
        link={connect.link}
        secondsLeft={connect.secondsLeft}
        error={connect.error}
        isCancelling={connect.isCancelling}
        onCancel={connect.cancel}
      />
    ) : step === "keys" ? (
      <OwnKeyStep
        isPending={isAdding}
        error={addError}
        onAdd={(key) => void addOwnKey(key).catch(() => undefined)}
        onLater={onOwnKeysLater}
        onImportOpenRouter={
          importOpenRouter ? () => importOpenRouter("keys") : undefined
        }
      />
    ) : step === "connected" ? (
      <ConnectedStep
        models={connectedModels.data?.data}
        isLoading={connectedModels.isPending}
        onContinue={() => setPhase("flow")}
      />
    ) : (
      <>
        {renderFlowStep(flow, step, {
          next: ownerNextSteps(flow, workspaceName),
          playgroundLine: PLAYGROUND_LINE,
        })}
        {turnedOnPricing && step === "source" ? (
          <p className="text-caption text-subtle w-full pt-6 text-center text-pretty md:w-[40rem]">
            Default pricing is on for this gateway, so models without a price
            are metered at public rates. You can turn it off in Settings.
          </p>
        ) : null}
      </>
    )

  return (
    <PageFrame
      step={step}
      direction={direction}
      isShowing={isShowing}
      isTall={step === "welcome" || step === "keys"}
      onBack={back === undefined ? undefined : goBack}
      dots={
        // Back on the phone, the steps before are done: no dots.
        flow.phoneResumes
          ? { count: 0, current: 0 }
          : { count: stages.length, current: stages.indexOf(STAGE[step]) }
      }
      error={flow.dismiss.error}
    >
      {content}
    </PageFrame>
  )
}

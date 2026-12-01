/**
 * The first request of someone an admin added to a workspace, as a page of
 * its own in place of the dashboard: whose workspace it is, then the request
 * flow every journey shares (`requestFlow.tsx`). The workspace and its models
 * are the admins', so there is nothing to name or connect.
 *
 * Offered only while the workspace has never served a request (`offer.ts`).
 */

import { useState } from "react"
import { FiKey, FiList, FiTerminal } from "react-icons/fi"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { CODING_TOOL_GUIDES } from "./codingToolSetup"
import { ownerNextSteps } from "./FirstRunPage"
import { JoiningStep } from "./JoiningStep"
import type { NextStep } from "./LandedStep"
import { PageFrame, useStepDirection } from "./PageFrame"
import {
  type FinishHow,
  type FlowStep,
  flowBack,
  isFlowShowing,
  type RequestFlow,
  renderFlowStep,
  useRequestFlow,
  useRequestFlowEffects,
} from "./requestFlow"

type Step = "joining" | FlowStep

/** What the dots count: the request and its outcome share the last one. */
type Stage = "joining" | "source" | "send"

const STAGE: Record<Step, Stage> = {
  joining: "joining",
  source: "source",
  handoff: "send",
  request: "send",
  landed: "send",
}

/** Where to go once the request has landed. */
function memberNextSteps(flow: RequestFlow): NextStep[] {
  return [
    flow.source === "agent"
      ? {
          icon: <FiList size={18} />,
          title: "See what your agent did",
          body: "Every call it made, with tokens and cost.",
          onPress: () => flow.finishAt("/traces"),
        }
      : {
          icon: <FiList size={18} />,
          title: "See your request",
          body: "Model, tokens, latency and cost, recorded for every call.",
          onPress: () => flow.finishAt("/traces"),
        },
    flow.source === "agent"
      ? {
          icon: <FiTerminal size={18} />,
          title: "Keep your agent on Otari",
          body: "Every session then runs through Otari.",
          onPress: () =>
            window.open(CODING_TOOL_GUIDES, "_blank", "noopener,noreferrer"),
        }
      : {
          icon: <FiTerminal size={18} />,
          title: "Connect your coding tool",
          body: "Claude Code, Codex, OpenCode and more.",
          onPress: () =>
            window.open(CODING_TOOL_GUIDES, "_blank", "noopener,noreferrer"),
        },
    {
      icon: <FiKey size={18} />,
      title: "Your API keys",
      body: "One per tool keeps each tool's calls apart.",
      onPress: () => flow.finishAt("/keys"),
    },
  ]
}

export function MemberPage({
  workspaceId,
  joins = true,
  onFinish,
}: {
  workspaceId: string
  /** Whether the workspace is someone else's, so the first screen says whose. */
  joins?: boolean
  onFinish: (how?: FinishHow) => void
}) {
  const flow = useRequestFlow({ workspaceId, onFinish })
  const { selected } = useSelectedWorkspace()
  const [hasJoined, setHasJoined] = useState(false)
  const workspaceName = selected?.name ?? "this workspace"

  const isReady = flow.data !== undefined && flow.hadWorkingKey !== undefined
  // A phone back after reaching its next step skips what led there.
  const step: Step =
    joins && !flow.isActivated && !flow.phoneResumes && !hasJoined
      ? "joining"
      : flow.flowStep
  const isShowing = isFlowShowing(flow, isReady)
  useRequestFlowEffects(flow, { step, isShowing })
  const { direction, markBack } = useStepDirection(step, isShowing)

  // The step back, none from the outcome, which cannot be undone.
  const flowBackTo = step === "joining" ? undefined : flowBack(flow, step)
  // The joining screen is not drawn for a phone that already reached its next
  // step, so there is nothing to go back to.
  const canJoin = joins && !flow.phoneResumes
  const back: Step | undefined =
    flowBackTo === "lead" ? (canJoin ? "joining" : undefined) : flowBackTo
  const goBack = () => {
    if (back === undefined) return
    markBack()
    if (back === "joining") setHasJoined(false)
    if (back === "source") flow.chooseSource(undefined)
  }

  const stages: Stage[] = [
    ...(joins ? (["joining"] as const) : []),
    // A phone has no fork: its next step is the last.
    ...(flow.isPhone ? [] : (["source"] as const)),
    "send",
  ]

  const content =
    step === "joining" ? (
      <JoiningStep
        workspaceName={workspaceName}
        onContinue={() => setHasJoined(true)}
      />
    ) : (
      renderFlowStep(flow, step, {
        next: joins
          ? memberNextSteps(flow)
          : ownerNextSteps(flow, selected?.name),
        playgroundLine: `Chat with this gateway's models now, in ${workspaceName}.`,
      })
    )

  return (
    <PageFrame
      step={step}
      direction={direction}
      isShowing={isShowing}
      isTall={step === "joining"}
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

import { useState } from "react"

import type { RemoteRunner, RemoteSession, RemoteSessionMode } from "@/client"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { Field } from "@/design-system/forms/Field"
import { Select } from "@/design-system/forms/Select"
import { useCreateRemoteSession } from "@/shared/api/remote"

import { MODE_DESCRIPTIONS, MODE_LABELS } from "./sessionEvents"

const MODES: readonly RemoteSessionMode[] = ["approval", "plan", "auto"]

/** The agent a runner offers that a new session starts with, Pi where it is one. */
function defaultAgent(runner: RemoteRunner | undefined): string {
  const agents = runner?.agents ?? []
  return (
    agents.find((one) => one.agent === "pi")?.agent ?? agents[0]?.agent ?? ""
  )
}

/**
 * Starts a session on one of the caller's online runners, in a project and
 * with an agent that runner offers. An agent that can hold a tool call for
 * approval also takes a mode; any other runs every call.
 */
export function StartSessionDialog({
  isOpen,
  onOpenChange,
  runners,
  onStarted,
}: {
  isOpen: boolean
  onOpenChange: (isOpen: boolean) => void
  runners: readonly RemoteRunner[]
  onStarted: (session: RemoteSession) => void
}) {
  const online = runners.filter((runner) => runner.reachability === "online")
  const [runnerId, setRunnerId] = useState(online[0]?.id ?? "")
  const runner = online.find((one) => one.id === runnerId)
  const [projectId, setProjectId] = useState(runner?.projects[0] ?? "")
  const [agent, setAgent] = useState(defaultAgent(runner))
  const [model, setModel] = useState("")
  const [mode, setMode] = useState<RemoteSessionMode>("approval")
  const create = useCreateRemoteSession()
  const holdsCalls =
    runner?.agents.find((one) => one.agent === agent)?.capabilities
      .approvals === true

  const chooseRunner = (id: string) => {
    const chosen = online.find((one) => one.id === id)
    setRunnerId(id)
    setProjectId(chosen?.projects[0] ?? "")
    setAgent(defaultAgent(chosen))
  }
  const submit = () =>
    create.mutate(
      {
        runner_id: runnerId,
        project_id: projectId,
        agent,
        model: model.trim() || null,
        mode: holdsCalls ? mode : null,
      },
      { onSuccess: onStarted },
    )

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={onOpenChange}
      title="Start a session"
      description="The agent runs on your runner, in the project's folder there."
      submitLabel="Start session"
      onSubmit={submit}
      isPending={create.isPending}
      error={create.error}
      isSubmitDisabled={!runner || !projectId || !agent}
    >
      <Select
        label="Runner"
        value={runnerId}
        onChange={chooseRunner}
        options={online.map((one) => ({ value: one.id, label: one.label }))}
        isRequired
      />
      <Select
        label="Project"
        value={projectId}
        onChange={setProjectId}
        options={(runner?.projects ?? []).map((project) => ({
          value: project,
          label: project,
        }))}
        isRequired
      />
      <Select
        label="Agent"
        value={agent}
        onChange={setAgent}
        options={(runner?.agents ?? []).map((one) => ({
          value: one.agent,
          label: one.label,
        }))}
        isRequired
      />
      {holdsCalls ? (
        <Select
          label="Mode"
          value={mode}
          onChange={(value) =>
            setMode(MODES.find((one) => one === value) ?? "approval")
          }
          options={MODES.map((one) => ({
            value: one,
            label: MODE_LABELS[one],
            description: MODE_DESCRIPTIONS[one],
          }))}
          description="You can switch it while the session runs."
          isRequired
        />
      ) : null}
      <Field
        label="Model"
        value={model}
        onChange={setModel}
        placeholder="The agent's default"
        description="Optional, in the agent's own naming."
      />
    </FormDialog>
  )
}

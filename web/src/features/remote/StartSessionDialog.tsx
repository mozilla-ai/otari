import { useState } from "react"

import type { RemoteRunner, RemoteSession } from "@/client"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { Field } from "@/design-system/forms/Field"
import { Select } from "@/design-system/forms/Select"
import { useCreateRemoteSession } from "@/shared/api/remote"

/** The agent a runner offers that a new session starts with, Pi where it is one. */
function defaultAgent(runner: RemoteRunner | undefined): string {
  const agents = runner?.agents ?? []
  return (
    agents.find((one) => one.agent === "pi")?.agent ?? agents[0]?.agent ?? ""
  )
}

/**
 * Starts a session on one of the caller's online runners, in a project and
 * with an agent that runner offers.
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
  const create = useCreateRemoteSession()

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

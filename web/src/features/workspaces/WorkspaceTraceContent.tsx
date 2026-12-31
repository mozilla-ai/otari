import { useState } from "react"

import type { Workspace } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { Checkbox } from "@/design-system/forms/Checkbox"
import { Toggle } from "@/design-system/forms/Toggle"
import { SettingRow } from "@/design-system/layout/SettingRow"
import {
  SettingsBlock,
  SettingsGroup,
} from "@/design-system/layout/SettingsGroup"
import { exceptionalAccess } from "@/features/traces/exceptionalAccess"
import { useTraceContentPolicy } from "@/shared/api/traces"
import {
  useDeleteWorkspaceTraceContent,
  useSetWorkspaceTraceContent,
} from "@/shared/api/workspaces"
import { useToast } from "@/shared/hooks/useToast"

const LABEL = "Keep what agent sessions were about"
const TOOL_OUTPUT_LABEL = "Keep what tools returned"

type Pending = "on" | "off" | "delete" | "tool-output-on" | "tool-output-off"

/**
 * Whether a workspace keeps what its agent sessions were about: the prompts
 * and tool calls its members' agents send.
 *
 * The explanation is always on the page rather than in a tooltip, because a
 * tooltip does not exist on a phone and this is what a manager has to read
 * before they act. It says outright who can read the content and when it goes,
 * because "in the same workspace" is what people will otherwise assume. Every
 * change asks first. Deleting what is stored is offered on its own as well as
 * with turning content off, so it stays reachable while content is off.
 *
 * Tool output has a switch of its own, offered only where the deployment keeps
 * it: the workspace can stop keeping it, never keep it where the deployment does not.
 */
export function WorkspaceTraceContent({
  workspace,
  canManage,
}: {
  workspace: Workspace
  canManage: boolean
}) {
  const { policy, isPending: policyPending } = useTraceContentPolicy()
  const available = policy.content_available
  const setContent = useSetWorkspaceTraceContent()
  const deleteContent = useDeleteWorkspaceTraceContent()
  const toast = useToast()
  const [pending, setPending] = useState<Pending>()
  const [deleteStored, setDeleteStored] = useState(false)
  const enabled = workspace.trace_content_enabled ?? false
  const toolOutputEnabled = workspace.trace_content_tool_output ?? true
  const exceptions = exceptionalAccess(policy.platform_break_glass)
  const toolOutput =
    policy.tool_output && toolOutputEnabled
      ? "On requests routed through Otari it also keeps what each tool returned. Never model responses."
      : "It does not keep what tools return, though any it kept before stays until it is deleted, and never model responses."
  const retention = `A session is deleted, with what it was about, ${policy.retention_days} days after its last activity, and ${policy.session_max_age_days} days after it started at the latest.`

  const close = () => {
    setPending(undefined)
    setDeleteStored(false)
    // Cleared on the way out, so an earlier action's error never shows on the next dialog.
    setContent.reset()
    deleteContent.reset()
  }
  const confirm = async () => {
    // A failure stays on the dialog, through `error` below, rather than escaping as an unhandled rejection.
    try {
      if (pending === "on" || pending === "off") {
        await setContent.mutateAsync({
          id: workspace.id,
          trace_content_enabled: pending === "on",
        })
      }
      if (pending === "tool-output-on" || pending === "tool-output-off") {
        await setContent.mutateAsync({
          id: workspace.id,
          trace_content_tool_output: pending === "tool-output-on",
        })
      }
      if (pending === "delete" || (pending === "off" && deleteStored)) {
        await deleteContent.mutateAsync(workspace.id)
        toast.show({
          title: "Session content deleted",
          description: workspace.name,
        })
      }
      close()
    } catch {
      // Shown by the dialog.
    }
  }

  return (
    <>
      <SettingsGroup>
        <SettingRow
          label={LABEL}
          help={
            available
              ? `Stores the prompt that starts each turn, the commands, file paths and arguments your agents' tools use, and what guardrail checks looked at. ${toolOutput} It is stored encrypted, though not end to end: this deployment holds the keys, so it can read it. Otari shows it only to the person whose session it is, unless they share a session for review. ${exceptions} Other members of this workspace, including its admins, see that a session ran and what it cost, but not what it was about. It is collected only for the workspace's current members; what is already stored stays until it is deleted, after its owner leaves too. Your agents also have to be set to send it. ${retention}`
              : `This deployment does not keep session content, so a workspace cannot turn it on. Sessions still record their tools, costs and outcomes. ${retention}`
          }
          control={
            <Toggle
              isSelected={available && enabled}
              onChange={(next) => setPending(next ? "on" : "off")}
              label={LABEL}
              isDisabled={
                !canManage ||
                !available ||
                policyPending ||
                setContent.isPending
              }
            />
          }
        />
        {available && policy.tool_output ? (
          <SettingRow
            label={TOOL_OUTPUT_LABEL}
            help="This deployment keeps what each tool returned on requests routed through Otari, such as file contents, command output and web pages. This workspace can stop keeping it."
            control={
              <Toggle
                isSelected={enabled && toolOutputEnabled}
                onChange={(next) =>
                  setPending(next ? "tool-output-on" : "tool-output-off")
                }
                label={TOOL_OUTPUT_LABEL}
                isDisabled={!canManage || !enabled || setContent.isPending}
              />
            }
          />
        ) : null}
        <SettingsBlock>
          <div>
            <Button
              variant="ghost"
              className="min-h-11 md:min-h-9"
              onPress={() => setPending("delete")}
              isDisabled={!canManage || deleteContent.isPending}
            >
              Delete stored session content
            </Button>
          </div>
          <ErrorBanner error={setContent.error ?? deleteContent.error} />
        </SettingsBlock>
      </SettingsGroup>
      <ConfirmDialog
        isOpen={pending !== undefined}
        onOpenChange={(open) => {
          if (!open) close()
        }}
        heading={
          pending === "on"
            ? "Keep what this workspace's sessions were about?"
            : pending === "off"
              ? "Stop keeping what sessions were about?"
              : pending === "tool-output-on"
                ? "Keep what tools returned?"
                : pending === "tool-output-off"
                  ? "Stop keeping what tools returned?"
                  : "Delete what this workspace's sessions were about?"
        }
        body={
          pending === "on" ? (
            <p>
              From the next request on, this workspace keeps the prompts and
              tool calls its members' agents send. Otari shows each person only
              their own sessions' content. Nobody else sees it, you included,
              unless they share a session with you. {exceptions} {retention}
            </p>
          ) : pending === "tool-output-on" ? (
            <p>
              From the next request on, requests routed through Otari also keep
              what each tool returned, which can include file contents and
              command output. Otari shows it only to the person whose session it
              is, unless they share a session. {retention}
            </p>
          ) : pending === "tool-output-off" ? (
            <p>
              No tool output is kept from the next request on, including content
              already sent and not yet stored. What is already stored stays
              until its sessions are deleted.
            </p>
          ) : pending === "off" ? (
            <div className="flex flex-col gap-3">
              <p>
                Nothing new is kept from the next export on, including content
                already sent and not yet stored. What is already stored stays
                until its sessions are deleted, unless you delete it now.
              </p>
              <Checkbox
                isSelected={deleteStored}
                onChange={setDeleteStored}
                hasTouchTarget
              >
                Also delete the content already stored
              </Checkbox>
            </div>
          ) : (
            <p>
              Deletes the prompts and tool calls stored for every session in
              this workspace, and anything sent but not yet stored. The
              sessions, their costs and outcomes stay. This cannot be undone.
            </p>
          )
        }
        confirmLabel={
          pending === "on"
            ? "Keep content"
            : pending === "off"
              ? "Stop keeping content"
              : pending === "tool-output-on"
                ? "Keep tool output"
                : pending === "tool-output-off"
                  ? "Stop keeping tool output"
                  : "Delete content"
        }
        confirmVariant={
          pending === "delete" || (pending === "off" && deleteStored)
            ? "danger"
            : "primary"
        }
        isPending={setContent.isPending || deleteContent.isPending}
        error={setContent.error ?? deleteContent.error}
        onConfirm={() => void confirm()}
      />
    </>
  )
}

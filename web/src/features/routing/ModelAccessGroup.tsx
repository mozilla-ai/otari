import { Link } from "@tanstack/react-router"
import { useState } from "react"

import { Button } from "@/design-system/actions/Button"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { EmptyMessage } from "@/design-system/feedback/EmptyMessage"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { Skeleton } from "@/design-system/feedback/Skeleton"
import { Segmented } from "@/design-system/navigation/Segmented"
import {
  type ModelAccessMode,
  useModelAccess,
  useSetModelAccess,
} from "@/shared/api/modelAccess"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"

import {
  type AccessRow,
  accessImpact,
  accessRows,
  accessUpdate,
  effectiveAccess,
  reachablePolicies,
} from "./modelAccess"
import { selectorText } from "./PolicyCells"
import { PolicyGroup } from "./PolicyGroup"
import type { PolicyDraft } from "./policyDraft"
import type { RoutingRow } from "./policyModel"

/** A list of models in a sentence: "a, b and c". */
function listOf(selectors: readonly string[]): string {
  const names = selectors.map(selectorText)
  if (names.length <= 1) return names.join("")
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`
}

/**
 * Which of a policy's models callers may name directly, and which they reach
 * only by sending the policy's own name.
 *
 * The rule is the workspace's, not the policy's: reserving a model here stops
 * every API key and Playground session of the workspace from sending it by
 * name, whichever policy they would otherwise use. That is why a save that
 * starts refusing a model asks first, and says what the clients that send it
 * today will see. The count of such clients is deliberately not stated: nothing
 * here measures it, and the Requests tab is where to look.
 *
 * Saved as one write, so every change in the section takes effect together.
 */
export function ModelAccessGroup({
  row,
  stored,
  isDeploymentWide,
  fallbackWorkspaceId,
}: {
  row: RoutingRow
  /** The policy as saved, whose models are the ones that can be reserved. */
  stored: PolicyDraft
  isDeploymentWide: boolean
  fallbackWorkspaceId: string | null
}) {
  const { memberships } = useSelectedWorkspace()
  const workspaceId = row.workspace_id ?? fallbackWorkspaceId
  // The surface a policy write takes, so a read and a write are answered by
  // the one that authorized the policy page itself.
  const scope = {
    isDeploymentWide: isDeploymentWide || workspaceId === null,
    workspaceId,
  }
  const access = useModelAccess(row.name, scope)
  const writer = useSetModelAccess()
  const [choices, setChoices] = useState<Record<string, ModelAccessMode>>({})
  const [isConfirming, setIsConfirming] = useState(false)
  const [isSaved, setIsSaved] = useState(false)

  const rows =
    access.data === undefined
      ? []
      : accessRows(row.name, stored, access.data.models)
  const impact = accessImpact(rows, choices)
  const isDirty =
    impact.restricting.length +
      impact.releasing.length +
      impact.granting.length >
    0
  const workspaceName =
    memberships.find((membership) => membership.workspace_id === workspaceId)
      ?.name ?? "this workspace"

  // A choice equal to what is stored is no change, so it is dropped rather
  // than kept, which is what lets a flip and a flip back read clean.
  const change = (entry: AccessRow, next: ModelAccessMode, grant = false) => {
    setIsSaved(false)
    setChoices((prev) => {
      const rest = { ...prev }
      delete rest[entry.selector]
      return next === entry.stored && !grant
        ? rest
        : { ...rest, [entry.selector]: next }
    })
  }

  const write = () =>
    writer.mutate(
      { name: row.name, scope, body: accessUpdate(rows, choices) },
      {
        onSuccess: () => {
          setChoices({})
          setIsConfirming(false)
          setIsSaved(true)
        },
      },
    )
  // Refusing a model is the change that breaks someone; opening one is not.
  const save = () =>
    impact.restricting.length > 0 ? setIsConfirming(true) : write()

  return (
    <PolicyGroup
      title="Model access"
      description={
        <>
          Choose whether callers in {workspaceName} can send each model by name,
          or only through approved policies. It applies to API keys and
          Playground sessions alike, and each key&apos;s own allow-list still
          decides what it may reach.
        </>
      }
      saveLabel="Save model access"
      isDirty={isDirty}
      canSave={access.data !== undefined && isDirty}
      isPending={writer.isPending && !isConfirming}
      error={isConfirming ? access.error : (access.error ?? writer.error)}
      onSave={save}
    >
      {access.isPending ? (
        <div aria-busy="true" className="flex flex-col gap-3">
          <p role="status" className="text-caption">
            Loading model access…
          </p>
          <Skeleton className="h-11 w-full" />
          <Skeleton className="h-11 w-full" />
        </div>
      ) : access.data === undefined ? (
        <div>
          <Button
            isPending={access.isFetching}
            onPress={() => void access.refetch()}
          >
            Try again
          </Button>
        </div>
      ) : rows.length === 0 ? (
        <EmptyMessage>
          This policy names no model yet, so there is nothing to reserve.
        </EmptyMessage>
      ) : (
        <ul aria-label="Model access" className="flex flex-col">
          {rows.map((entry) => (
            <AccessRowItem
              key={entry.selector}
              policyName={row.name}
              row={entry}
              value={effectiveAccess(entry, choices)}
              approving={choices[entry.selector] === "policy_only"}
              onChange={(next) => change(entry, next)}
              onToggleGrant={() =>
                change(entry, "policy_only", !choices[entry.selector])
              }
            />
          ))}
        </ul>
      )}

      {impact.restricting.length > 0 ? (
        <InfoBanner tone="warning">
          Once saved, a client that sends {listOf(impact.restricting)} by name
          gets a 403 (<code>model_policy_only</code>) instead of an answer.
          Point it at <code>{row.name}</code> first. The{" "}
          <Link to="/requests" className="text-link hover:underline">
            Requests tab
          </Link>{" "}
          shows what clients send today.
        </InfoBanner>
      ) : null}
      {impact.releasing.length > 0 ? (
        <InfoBanner>
          Once saved, callers can send {listOf(impact.releasing)} by name again,
          within what their keys allow.
        </InfoBanner>
      ) : null}
      {impact.granting.length > 0 ? (
        <InfoBanner>
          Once saved, <code>{row.name}</code> can also use{" "}
          {listOf(impact.granting)}.
        </InfoBanner>
      ) : null}
      {isSaved && !isDirty ? (
        <p role="status" className="text-caption">
          Model access saved. It applies to new requests.
        </p>
      ) : null}

      <ConfirmDialog
        isOpen={isConfirming}
        onOpenChange={setIsConfirming}
        heading="Restrict direct access?"
        body={
          <>
            Clients that send {listOf(impact.restricting)} by name will get a
            403 (<code>model_policy_only</code>) as soon as this is saved. They
            keep working only if they send <code>{row.name}</code> instead.
          </>
        }
        confirmLabel="Restrict direct access"
        isPending={writer.isPending}
        error={writer.error}
        onConfirm={write}
      />
    </PolicyGroup>
  )
}

function AccessRowItem({
  policyName,
  row,
  value,
  approving,
  onChange,
  onToggleGrant,
}: {
  policyName: string
  row: AccessRow
  value: ModelAccessMode
  approving: boolean
  onChange: (next: ModelAccessMode) => void
  onToggleGrant: () => void
}) {
  const label = selectorText(row.selector)
  const through = reachablePolicies(policyName, row, approving)
  const showGrant =
    value === "policy_only" &&
    row.stored === "policy_only" &&
    row.role !== "" &&
    !row.approved
  return (
    <li className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-border py-3 first:border-t">
      <div className="flex min-w-0 flex-col gap-1">
        <span className="break-words text-emphasis">{label}</span>
        <span className="text-caption">
          {[
            row.role === "" ? "No longer in this policy" : row.role,
            value === "direct"
              ? "Callers can send it by name"
              : through.length === 0
                ? "No policy can reach it"
                : `Only through ${through.join(", ")}`,
          ].join(" · ")}
        </span>
      </div>
      {row.inheritedFrom ? (
        <span className="text-caption">
          Access inherits the reservation on {selectorText(row.inheritedFrom)}.
        </span>
      ) : (
        <div className="flex flex-wrap items-center gap-2">
          {showGrant ? (
            <Button
              size="sm"
              aria-label={
                approving
                  ? `Undo policy grant for ${label}`
                  : `Allow through ${policyName} (${label})`
              }
              onPress={onToggleGrant}
            >
              {approving ? "Undo policy grant" : `Allow through ${policyName}`}
            </Button>
          ) : null}
          <Segmented
            label={`Access to ${label}`}
            options={[
              { value: "direct", label: "Direct" },
              { value: "policy_only", label: "Policy only" },
            ]}
            value={value}
            onChange={(next) => onChange(next as ModelAccessMode)}
          />
        </div>
      )}
    </li>
  )
}

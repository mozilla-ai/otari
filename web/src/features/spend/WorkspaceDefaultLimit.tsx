import { useState } from "react"
import { FiDollarSign, FiTrash2 } from "react-icons/fi"
import { Button } from "@/design-system/actions/Button"
import { RowAction, RowActionRow } from "@/design-system/actions/RowAction"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { LimitDialog } from "@/features/spend/LimitDialog"
import {
  DEFAULT_LIMIT_DESCRIPTION,
  DEFAULT_LIMIT_REACH,
  defaultLimitTitle,
} from "@/features/spend/limitCopy"
import { perWords } from "@/features/spend/limits"
import {
  budgetSharedWith,
  isBudgetShared,
  sharedBudgetWords,
  UNSHARED,
} from "@/features/spend/sharedBudget"
import {
  useAllSpendCeilings,
  useCreateOrganizationBudget,
  useDeleteOrganizationBudget,
  useRefreshSpendCeilings,
  useUpdateOrganizationBudget,
} from "@/shared/api/budgets"
import { useOrganizationMembers } from "@/shared/api/organizations"
import {
  useAllWorkspaceBudgetDefaults,
  useCreateWorkspaceBudgetDefault,
  useDeleteWorkspaceBudgetDefault,
  useWorkspaceBudgetDefaults,
  useWorkspaces,
} from "@/shared/api/workspaces"
import { formatUsd } from "@/shared/helpers/format"

const NO_IDS: string[] = []

interface LimitedWorkspace {
  id: string
  name: string
}

/**
 * The limit a workspace gives each person added to it, newcomers included, so
 * a team is capped once rather than person by person. A person's own limit on
 * the row below binds as well; the tighter of the two is the one that bites.
 * Of several workspaces it asks which first, since each has its own.
 */
export function WorkspaceDefaultLimit({
  workspaces,
}: {
  /** The one the page shows, or every one it spans. */
  workspaces: readonly LimitedWorkspace[]
}) {
  const [pickedId, setPickedId] = useState("")
  const asks = workspaces.length > 1
  const shown = asks
    ? workspaces.find((one) => one.id === pickedId)
    : workspaces[0]
  const workspaceId = shown?.id ?? null
  const defaults = useWorkspaceBudgetDefaults(workspaceId)
  const createBudget = useCreateOrganizationBudget()
  const updateBudget = useUpdateOrganizationBudget()
  const deleteBudget = useDeleteOrganizationBudget()
  const createDefault = useCreateWorkspaceBudgetDefault()
  const deleteDefault = useDeleteWorkspaceBudgetDefault()
  const refreshCeilings = useRefreshSpendCeilings()
  // The workspace the editor was opened for: the list can lose it while open,
  // and the amount typed must not land on the one shown instead.
  const [editingId, setEditingId] = useState("")
  const isEditing = editingId !== "" && editingId === workspaceId
  // Kept with its workspace: a removal can fail after another one is picked.
  const [failure, setFailure] = useState<{
    workspaceId: string
    error: unknown
  }>()
  const error = failure?.workspaceId === workspaceId ? failure.error : undefined
  // Bound like the editor: the confirmation must not move to another workspace.
  const [removingId, setRemovingId] = useState("")
  const isRemoving = removingId !== "" && removingId === workspaceId
  // Read while the editor is open: a default holds a budget, which other
  // workspaces and limits may hold too, and the editor names them.
  const hasDefault = (defaults.data ?? []).some(
    (one) => one.provider_key_id === null,
  )
  const isCheckingSharing = isEditing && hasDefault
  const allWorkspaces = useWorkspaces(isCheckingSharing)
  const allDefaults = useAllWorkspaceBudgetDefaults(
    isCheckingSharing
      ? (allWorkspaces.data ?? []).map((one) => one.id)
      : NO_IDS,
  )
  const ceilings = useAllSpendCeilings(isCheckingSharing)
  const members = useOrganizationMembers(isCheckingSharing)

  if (workspaces.length === 0) return null
  // An unread list is not an empty one: setting a limit over it would make a
  // second default beside the one it could not see.
  const isUnread = defaults.data === undefined && defaults.isError
  if (isUnread && !asks) return <ErrorBanner error={defaults.error} />
  const current = (defaults.data ?? []).find(
    (one) => one.provider_key_id === null,
  )
  // $0 is a limit: nothing may be spent.
  const max = current?.max_budget ?? null
  const workspace = shown?.name ?? ""
  const sharingReads = [allWorkspaces, ceilings, members]
  const isSharingUnread =
    sharingReads.some((read) => read.isError) || allDefaults.error !== null
  const isSharingKnown =
    !isSharingUnread &&
    sharingReads.every((read) => read.data !== undefined) &&
    allDefaults.isSuccess
  const sharing =
    current && workspaceId && isSharingKnown
      ? budgetSharedWith({
          budgetId: current.budget_id,
          workspaceId,
          defaults: allDefaults.data,
          ceilings: ceilings.data ?? [],
          members: members.data ?? [],
          workspaceName: (id) =>
            allWorkspaces.data?.find((one) => one.id === id)?.name ??
            members.data
              ?.flatMap((member) => member.workspaces ?? [])
              .find((place) => place.workspace_id === id)?.workspace_name ??
            "another workspace",
        })
      : UNSHARED
  const isShared = isBudgetShared(sharing)

  const save = async (amount: number) => {
    if (!workspaceId) return
    setFailure(undefined)
    try {
      if (current) {
        await updateBudget.mutateAsync({
          id: current.budget_id,
          body: { max_budget: amount },
        })
      } else {
        const budget = await createBudget.mutateAsync({
          name: `Each person added to ${workspace}, monthly`,
          max_budget: amount,
          reset_alignment: "calendar_month",
        })
        try {
          await createDefault.mutateAsync({
            workspaceId,
            body: { budget_id: budget.budget_id },
          })
        } catch (caught) {
          // A budget nothing points at would be left behind on every retry.
          await deleteBudget
            .mutateAsync(budget.budget_id)
            .catch(() => undefined)
          throw caught
        }
        // The default caps everyone already added as it is made, after the
        // budget's own write refreshed the ceilings.
        refreshCeilings()
      }
      setEditingId("")
    } catch (caught) {
      setFailure({ workspaceId, error: caught })
    }
  }

  const remove = async () => {
    if (!current || !workspaceId) return
    setFailure(undefined)
    try {
      await deleteDefault.mutateAsync({ workspaceId, defaultId: current.id })
    } catch (caught) {
      setFailure({ workspaceId, error: caught })
      return
    }
    setRemovingId("")
    // Best effort once the default is gone: the people it reached keep their
    // limits, which hold the budget, and the server refuses to delete a budget
    // in use. Only an unused one goes, and one left behind caps nobody.
    await deleteBudget.mutateAsync(current.budget_id).catch(() => undefined)
  }

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-3 border-y border-border py-3">
        <span className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 text-sm">
          <span className="text-foreground">
            Default limit for each person added to
            {asks ? "" : ` ${workspace}`}
          </span>
          {asks ? (
            <FilterSelect
              ariaLabel="Workspace whose default limit to show"
              value={shown?.id ?? ""}
              onChange={setPickedId}
              options={[
                ...(shown ? [] : [{ value: "", label: "Choose a workspace" }]),
                ...workspaces.map(({ id, name }) => ({
                  value: id,
                  label: name,
                })),
              ]}
            />
          ) : null}
          {shown && !isUnread ? (
            <span className="text-muted tabular-nums">
              {defaults.data === undefined
                ? "…"
                : current && max !== null
                  ? [formatUsd(max), perWords(current) || "in total"].join(" ")
                  : "None yet"}
            </span>
          ) : null}
        </span>
        {current ? (
          <RowActionRow>
            <RowAction
              icon={FiDollarSign}
              label="Change spend limit…"
              onPress={() => {
                setFailure(undefined)
                setEditingId(workspaceId ?? "")
              }}
            />
            <RowAction
              icon={FiTrash2}
              label="Remove default limit…"
              isDestructive
              onPress={() => {
                setFailure(undefined)
                setRemovingId(workspaceId ?? "")
              }}
            />
          </RowActionRow>
        ) : defaults.data !== undefined ? (
          <Button
            size="sm"
            onPress={() => {
              setFailure(undefined)
              setEditingId(workspaceId ?? "")
            }}
          >
            Set default limit
          </Button>
        ) : null}
      </div>
      {max !== null ? (
        <p className="text-caption">{DEFAULT_LIMIT_REACH}</p>
      ) : null}
      <ErrorBanner
        error={
          (isRemoving ? undefined : error) ??
          (isUnread ? defaults.error : undefined)
        }
      />
      <ConfirmDialog
        isOpen={isRemoving && current !== undefined}
        onOpenChange={(open) => {
          if (!open) setRemovingId("")
        }}
        heading={`Remove ${workspace}’s default limit?`}
        body={`People added to ${workspace} from now on will not get it. Everyone added so far keeps the limit they have now.`}
        confirmLabel="Remove default limit"
        isPending={deleteDefault.isPending}
        error={error}
        onConfirm={() => void remove()}
      />
      {isEditing ? (
        <LimitDialog
          isOpen
          onOpenChange={(open) => {
            if (!open) setEditingId("")
          }}
          title={defaultLimitTitle(workspace)}
          description={DEFAULT_LIMIT_DESCRIPTION}
          initial={max !== null ? String(max) : ""}
          period={current}
          isPending={
            createBudget.isPending ||
            updateBudget.isPending ||
            createDefault.isPending
          }
          error={error}
          notice={
            !current
              ? ""
              : isSharingUnread
                ? "Otari could not check whether other workspaces or limits use this budget. Saving changes every limit that does."
                : sharedBudgetWords(sharing, workspace)
          }
          submitLabel={isShared ? "Update shared budget" : "Save limit"}
          isSubmitBlocked={
            Boolean(current) && !isSharingKnown && !isSharingUnread
          }
          onSave={(amount) => void save(amount)}
        />
      ) : null}
    </div>
  )
}

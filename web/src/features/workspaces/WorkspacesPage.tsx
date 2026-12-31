import { Button } from "@heroui/react"
import { Link } from "@tanstack/react-router"
import { type RefObject, useEffect, useMemo, useRef, useState } from "react"
import { FiTrash2 } from "react-icons/fi"

import type { Workspace } from "@/client"
import { RowAction, RowActionRow } from "@/design-system/actions/RowAction"
import { DataTable, type DataTableColumn } from "@/design-system/data/DataTable"
import { ConfirmDialog } from "@/design-system/feedback/ConfirmDialog"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { errorMessage } from "@/design-system/feedback/errorMessage"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { Field } from "@/design-system/forms/Field"
import { useDirtySnapshot } from "@/design-system/forms/useDirtySnapshot"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { TableScrollFrame } from "@/design-system/layout/TableScrollFrame"
import { budgetLabeler, shortBudgetId } from "@/features/budgets/budgetLabel"
import { canManage } from "@/features/organization/roles"
import { departureSummary } from "@/features/workspaces/providerKeyDepartures"
import {
  DefaultBudgetPicker,
  NO_DEFAULT,
} from "@/features/workspaces/WorkspaceBudgetDefaults"
import { useBudgets } from "@/shared/api/budgets"
import { ApiError } from "@/shared/api/client"
import {
  useDeploymentOperator,
  useOrganizationContext,
} from "@/shared/api/organizations"
import {
  useAllWorkspaceBudgetDefaults,
  useAllWorkspaceProviderKeys,
  useCreateWorkspace,
  useCreateWorkspaceBudgetDefault,
  useDeleteWorkspace,
  useWorkspaces,
} from "@/shared/api/workspaces"
import { formatDate } from "@/shared/helpers/format"

// Workspaces are the unit inside an organization that work is scoped to. This
// page lists the ones the caller can see, and opening a row reveals its roster:
// a workspace's members are only ever a subset of the organization's, which is
// why adding one is a picker over the roster rather than an invitation.

// The workspace vocabulary is the organization one: four fixed roles, the same
// spellings, published on both requests. `asMembershipRole` narrows a picker's
// string back to it.
const getWorkspaceRowKey = (workspace: Workspace): string => workspace.id

/**
 * How many workspaces the provider-key column will fan out across.
 *
 * The summary costs one read per workspace, and the list above it is a
 * `fetchAllPaged` walk whose own ceiling is 100 pages of 1000, so nothing else
 * here bounds the fan-out. The column is a convenience, which is not worth tens
 * of thousands of requests to a large tenant: past this many workspaces it is
 * dropped rather than fetched, until an organization-scoped batch read exists
 * to answer it in one.
 */
const PROVIDER_KEY_SUMMARY_LIMIT = 25

const LAST_WORKSPACE_REASON =
  "An organization keeps at least one workspace; create another first"

// How long the submit holds before a create that navigates hands the page over.
// Long enough for the spinner to register as this press having done something,
// short enough not to be a wait: the operator should read it as the button
// acknowledging them, not as the gateway being slow. How long the shipped beat
// lasts, and nothing a test has to sit through: `hold` below is the seam for
// that, and it is a gate rather than a duration so a test can own when the beat
// ends instead of guessing at a margin over this number.
const ENTER_HOLD_MS = 800

// The shipped beat, as a gate. A caller that wants to own when it opens (the
// tests do, so the dismissal window is entered and left on purpose rather than
// slept through) passes its own.
const defaultHold = () =>
  new Promise<void>((resolve) => {
    setTimeout(resolve, ENTER_HOLD_MS)
  })

/**
 * The one form that creates a workspace, wherever it is offered from.
 *
 * Exported because the scope switcher offers the same action (the navigation
 * design puts "Create workspace" at the foot of that menu), and two forms over
 * one endpoint drift: one of them grows the description field, or the ownership
 * note, and the other does not.
 *
 * Fields only: the caller frames it. A band is not portable between the two
 * callers, because `.otari-bleed` escapes to `100cqw`, which is `<main>`, and
 * the switcher's modal is portalled out of it: the band came out a viewport
 * wide there and the dialog clipped it away to an empty modal.
 */
export function CreateWorkspaceForm({
  isOpen,
  onClose,
  onCreated,
  hold = defaultHold,
  returnFocusRef,
}: {
  isOpen: boolean
  onClose: () => void
  /** Where focus goes when the opener has gone; see `FormDialog`. */
  returnFocusRef?: RefObject<HTMLElement | null>
  /**
   * The acknowledged-press beat, as a gate rather than a duration. Defaults to
   * `ENTER_HOLD_MS` of wall clock; a test supplies one it opens itself, so the
   * dismissal window is entered and left deterministically instead of by a
   * sleep long enough to have outlasted it.
   */
  hold?: () => Promise<void>
  // Fired once the workspace exists (and its default budget, when one was
  // picked), so the caller that opened the form can follow the new workspace.
  // The list page does not need it: it is already looking at the row that
  // appeared. The scope switcher does, because creating from there is a request
  // to work in the new workspace, not just to add it.
  onCreated?: (workspace: Workspace) => void
}) {
  const create = useCreateWorkspace()
  const createDefault = useCreateWorkspaceBudgetDefault()
  // `/budgets` 403s for a non-operator, so the read and its picker are skipped.
  // Resolved here, not passed in, because the scope switcher renders this form.
  const { isOperator } = useDeploymentOperator()
  const budgets = useBudgets(isOperator)
  const [name, setName] = useState("")
  const [description, setDescription] = useState("")
  const [budgetId, setBudgetId] = useState(NO_DEFAULT)
  // The hold is running, on a form whose submit navigates. Kept separately from
  // the mutations' own pending flags, because it outlives them: the request can
  // answer in 90ms and the button still has a beat left to serve.
  const [holding, setHolding] = useState(false)
  // Whether this form is still the one on screen. The hold outlives the render
  // that started it, so a dismissal during it would otherwise still hand the
  // page over: the operator cancels and is taken somewhere anyway. Disabling
  // Cancel is not enough on its own, because Escape and a click outside dismiss
  // the modal too, and neither goes through a button.
  const active = useRef(true)
  const budgetRef = useRef<HTMLDivElement>(null)
  // Set on the way in as well as cleared on the way out. StrictMode remounts
  // every component once in development (`main.tsx` wraps the app in it), which
  // runs mount, cleanup, mount: a cleanup-only effect would leave this `false`
  // for the rest of the session, and every create would then return early and
  // leave the modal open with the button spinning. `VerifyEmailPage` carries the
  // same hazard for the same reason.
  useEffect(() => {
    active.current = true
    return () => {
      active.current = false
    }
  }, [])
  // The browser drops focus from a field that is disabled under it, which
  // leaves the dialog deaf to Escape.
  const defaultFailed = createDefault.isError
  useEffect(() => {
    if (!defaultFailed) return
    const focused = document.activeElement
    if (focused === document.body || focused?.matches(":disabled")) {
      // Scrolling to it would take the error out of view on a short screen.
      budgetRef.current?.querySelector("button")?.focus({ preventScroll: true })
    }
  }, [defaultFailed])
  const trimmed = name.trim()
  // One snapshot of everything the form owns, seeded on mount: dirty means
  // "differs from what was seeded", and a field added to the form is added here
  // or the guard cannot see it. A predicate of empties had already forgotten
  // `budgetId`, so picking a default member budget and pressing Escape
  // discarded it with no guard.
  const { isDirty } = useDirtySnapshot({ name, description, budgetId })
  // The submit promises the navigation only where it performs one, so the label
  // and the hold below are read off the same prop that does it. A form whose
  // button said "and open" while nothing opened would be the worse bug of the
  // two this fixes.
  const entersWorkspace = onCreated !== undefined
  const isPending = create.isPending || createDefault.isPending || holding
  // Only a refusal *about the name* belongs on the name. These three are the
  // ones this endpoint answers with when the input is the problem: taken (409),
  // malformed (400), or rejected by the schema (422). A 403, a 500 or a dropped
  // connection is not something the operator can fix by retyping, and reddening
  // the field for it would tell them, and assistive tech, that it was.
  const nameRefusal =
    create.error instanceof ApiError &&
    [400, 409, 422].includes(create.error.status)
      ? create.error
      : null
  // Everything else the form can fail on, in the one place that is not a field:
  // a create that failed for another reason, and the default-budget call, which
  // fails after the workspace already exists.
  const bannerError = createDefault.error ?? (nameRefusal ? null : create.error)
  // Set once the workspace exists, which leaves only its default to retry.
  const created = create.data
  const submit = () => {
    // Started before the request, not after it answers, so the two run
    // together: the operator waits a beat, not a beat plus a round
    // trip. A create slower than the hold keeps the spinner until it
    // answers, which is the honest reading of the same indicator.
    const held = entersWorkspace ? hold() : Promise.resolve()
    setHolding(entersWorkspace)
    createDefault.reset()
    // The default is a second call: the workspace has to exist
    // before anything can be defaulted onto its members. A failure
    // here leaves the workspace created and undefaulted, which the
    // banner reports and a second submit retries.
    const applyDefault = (workspace: Workspace) => {
      const finish = async () => {
        await held
        // Dismissed while it was held: the workspace exists, and
        // the list and the switcher will both show it, but the
        // operator said not to go there.
        if (!active.current) return
        // No setHolding here: nothing unmounts this form, so what
        // releases the button is the remount on the next open, which both
        // callers get by keying it on an open counter. The failure paths
        // below release it in place.
        onClose()
        onCreated?.(workspace)
      }
      if (budgetId === NO_DEFAULT) {
        void finish()
        return
      }
      createDefault.mutate(
        {
          workspaceId: workspace.id,
          body: { budget_id: budgetId },
        },
        {
          onSuccess: () => {
            void finish()
          },
          onError: () => setHolding(false),
        },
      )
    }
    if (created) {
      applyDefault(created)
      return
    }
    create.mutate(
      { name: trimmed, description: description.trim() || null },
      { onSuccess: applyDefault, onError: () => setHolding(false) },
    )
  }

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={(open) => {
        if (!open) onClose()
      }}
      title="New workspace"
      submitLabel={entersWorkspace ? "Create and open" : "Create workspace"}
      onSubmit={submit}
      isPending={isPending}
      isSubmitDisabled={created === undefined && trimmed === ""}
      isDirty={isDirty}
      returnFocusRef={returnFocusRef}
      // A refusal about the name is carried by the name, not by a block above
      // the form. What reaches the banner is what no field state can honestly
      // say: a failure the operator cannot retype their way out of, and the
      // default-budget call, which is a separate call about a different control
      // and fails after the workspace already exists.
      error={bannerError}
    >
      <Field
        label="Name"
        value={created?.name ?? name}
        onChange={(next) => {
          setName(next)
          // The refusal was about the name that produced it, so editing the
          // name retires it. Without this the field stays red while the
          // operator types the correction, and the button they press next
          // looks like it is retrying a rejected name. Reset on any create
          // error, not just a name one: the banner's copy is about the
          // attempt, and the attempt is what editing the name replaces.
          if (create.error) create.reset()
        }}
        placeholder="Production"
        isDisabled={created !== undefined}
        isRequired
        autoFocus
        isInvalid={nameRefusal !== null}
        errorMessage={nameRefusal ? errorMessage(nameRefusal) : undefined}
        // Dropped while the refusal is up, rather than shown above it: `Field`
        // renders the two as separate rows, and a modal that grows a line when
        // it reports a problem moves the fields under the pointer that caused
        // it. The refusal is the more useful of the two at that moment.
        description={
          nameRefusal
            ? undefined
            : "Unique within this organization. You become its owner."
        }
      />
      <Field
        label="Description (optional)"
        value={description}
        onChange={setDescription}
        isDisabled={created !== undefined}
        // No description under it, so no line held open for one. See forms.md:
        // the reserve exists for an error to replace a description in.
        shouldReserveMessage={false}
      />
      {/* Withheld from a caller who does not operate the deployment: the
          picker's options come from the operator-gated `/budgets` read, so
          offering it would be offering a control whose list is empty and whose
          save cannot succeed. */}
      {isOperator ? (
        <div ref={budgetRef}>
          <DefaultBudgetPicker
            budgets={budgets.data ?? []}
            value={budgetId}
            onChange={setBudgetId}
          />
        </div>
      ) : null}
    </FormDialog>
  )
}

export function WorkspacesPage() {
  const context = useOrganizationContext()
  const workspaces = useWorkspaces()
  // `/budgets` 403s for a non-operator, so the read and its column are skipped.
  const { isOperator } = useDeploymentOperator()
  const budgets = useBudgets(isOperator)
  const remove = useDeleteWorkspace()

  const [creating, setCreating] = useState(false)
  // Bumped on each open, and the create form is keyed on it, so the draft is
  // fresh every time and untouched through the exit: the dialog keeps its
  // content while it animates out, so clearing on the way out would blank the
  // body in front of the operator. See dialogs.md, "A draft is fresh on every
  // open and untouched through the exit".
  const [creatingCount, setCreatingCount] = useState(0)
  // Where focus lands when the empty state's CTA has gone, which is what the
  // first workspace created does to it.
  const createButtonRef = useRef<HTMLButtonElement>(null)
  const openCreate = () => {
    setCreatingCount((n) => n + 1)
    setCreating(true)
  }
  const [deleting, setDeleting] = useState<Workspace>()

  const rows = workspaces.data ?? []
  const workspaceIds = useMemo(() => rows.map((row) => row.id), [rows])
  // Emptied rather than fetched for a non-operator: the fan-out itself is
  // workspace-scoped and would answer, but this page only reads it into the
  // withheld column below.
  const workspaceDefaults = useAllWorkspaceBudgetDefaults(
    isOperator ? workspaceIds : [],
  )
  // The budget each workspace hands to its members, by workspace. Only the
  // aggregate default (no provider narrowing) is named: that is the one the
  // edit form sets, and a narrowed one is the budget's business, where it shows
  // under "Default for".
  const defaultBudgetName = useMemo(() => {
    const known = budgets.data ?? []
    const nameBudget = budgetLabeler(known)
    const names = new Map(
      known.map((budget) => [budget.budget_id, nameBudget(budget)]),
    )
    // A default naming a budget this page did not read has nothing to derive a
    // label from, so the id is all there is left to show.
    return new Map(
      workspaceDefaults.data
        .filter(({ default: row }) => row.provider_key_id === null)
        .map(({ workspaceId, default: row }) => [
          workspaceId,
          names.get(row.budget_id) ?? shortBudgetId(row.budget_id),
        ]),
    )
  }, [budgets.data, workspaceDefaults.data])
  // Only once the list has actually answered: an empty list while loading is
  // not one workspace, and disabling on it would flicker.
  const isOnlyWorkspace = workspaces.isSuccess && rows.length === 1
  const manages = canManage(context.data)
  // Emptied for a caller who cannot manage the organization, and the column
  // dropped with it below: this summarizes what the edit form holds, which is
  // the one place a departure can be changed, so a caller who cannot open that
  // form is neither offered the summary nor made to pay N reads for it. Its
  // failure is not surfaced for the same reason the defaults' is not: a column
  // that could not be read says nothing rather than turning the list into an
  // error page.
  const providerKeys = useAllWorkspaceProviderKeys(
    manages && workspaceIds.length <= PROVIDER_KEY_SUMMARY_LIMIT
      ? workspaceIds
      : [],
  )
  // And dropped again where no workspace has a key to depart from, which is
  // the usual state of a deployment whose organization holds no provider keys
  // of its own, so the column would otherwise be a header over blank cells.
  // Read from the answer rather than from the surface, because the surface is
  // published whether or not any key exists.
  const holdsProviderKeys = [...providerKeys.data.values()].some(
    (rows) => rows.length > 0,
  )
  // Not gated on `creating`: unmounting the empty state when the dialog opens
  // takes away the node react-aria restores focus to, so closing drops focus to
  // `<body>`. `PageIntro`'s action is ungated for the same reason.
  const showOnboarding = !workspaces.isLoading && rows.length === 0

  // The default-budget column is dropped, not emptied, for a caller who cannot
  // read the budget names it shows; see the note on `isOperator` above.
  const columns = useMemo<DataTableColumn<Workspace>[]>(() => {
    const all: DataTableColumn<Workspace>[] = [
      {
        id: "name",
        header: "Workspace",
        isRowHeader: true,
        cell: (workspace) => (
          <div className="flex flex-col gap-0.5">
            {/* The workspace's own page, where its settings, members and
                access live. On a touch screen the target grows to 44px by
                padding it gives straight back, so the row keeps its pitch;
                `relative` keeps the description after it from covering the
                lower half. */}
            <Link
              to="/workspaces/$workspaceId"
              params={{ workspaceId: workspace.id }}
              className="relative text-body text-link hover:text-link-hover pointer-coarse:-my-3 pointer-coarse:py-3"
            >
              {workspace.name}
            </Link>
            {/* One line, truncated. Capping this lane so the columns after it
                stay adjacent is what made the description wrap and took two
                rows off the 58px pitch, which is the same trade the members
                table already resolved this way: the row keeps its rhythm and
                the full text stays in the title. */}
            {workspace.description ? (
              <span
                className="truncate text-xs text-muted"
                title={workspace.description}
              >
                {workspace.description}
              </span>
            ) : null}
          </div>
        ),
      },
      {
        id: "created",
        header: "Created",
        cell: (workspace) => (
          <span className="text-muted">{formatDate(workspace.created_at)}</span>
        ),
      },
      {
        id: "default-budget",
        header: "Default member budget",
        cell: (workspace) => {
          const name = defaultBudgetName.get(workspace.id)
          // A name, not a chip. It is the budget's own name and nothing
          // else in the row is boxed, so the box was the only thing making it
          // look like a different kind of value from its neighbors.
          return name ? (
            <span className="text-sm text-foreground">{name}</span>
          ) : (
            <span className="text-xs text-subtle">None</span>
          )
        },
      },
      {
        id: "provider-keys",
        header: "Provider keys",
        cell: (workspace) => {
          const summary = departureSummary(providerKeys.data.get(workspace.id))
          if (summary === undefined) return null
          // The muted rung for "nothing to see", the foreground one for a
          // departure, which is the same pairing the default-budget cell makes.
          return summary.hasDepartures ? (
            <span className="text-sm text-foreground">{summary.text}</span>
          ) : (
            <span className="text-xs text-subtle">{summary.text}</span>
          )
        },
      },
      {
        id: "actions",
        header: "Actions",
        align: "end",
        cell: (workspace) => (
          <RowActionRow>
            {/* The server keeps every organization on at least one workspace
                (`LastWorkspaceError`), and first boot is the one-workspace
                state, so the ordinary case would be a button that always
                refuses. Say why instead of offering the refusal. The reason
                goes in the name, following the membership controls: a disabled
                control takes no focus, so the name is what reaches assistive
                tech, and `RowAction` repeats it on a `title` for the pointer. */}
            <RowAction
              icon={FiTrash2}
              label="Delete…"
              isDestructive
              ariaLabel={
                isOnlyWorkspace
                  ? `Delete ${workspace.name} (${LAST_WORKSPACE_REASON})`
                  : undefined
              }
              isDisabled={!manages || isOnlyWorkspace}
              onPress={() => setDeleting(workspace)}
            />
          </RowActionRow>
        ),
      },
    ]
    return all.filter((column) => {
      if (column.id === "default-budget") return isOperator
      if (column.id === "provider-keys") return manages && holdsProviderKeys
      return true
    })
  }, [
    manages,
    isOnlyWorkspace,
    defaultBudgetName,
    isOperator,
    providerKeys.data,
    holdsProviderKeys,
  ])

  return (
    <PageStack>
      <PageIntro
        title="Workspaces"
        action={
          !manages ? null : (
            <Button
              ref={createButtonRef}
              variant="primary"
              onPress={openCreate}
            >
              Create workspace
            </Button>
          )
        }
      />

      {/* `remove.error` is deliberately absent: the confirm dialog renders that
          mutation's error itself, and listing it here too paints the same
          message twice, once behind the open dialog. */}
      <ErrorBanner error={context.error ?? workspaces.error} />

      {/* Withheld until the context answers, so an owner is not told for one
          paint that they may not manage their own workspaces. */}
      {context.isLoading || manages ? null : (
        <InfoBanner>
          Only organization owners and admins can create, edit, or delete
          workspaces.
        </InfoBanner>
      )}

      <CreateWorkspaceForm
        key={creatingCount}
        isOpen={creating}
        onClose={() => setCreating(false)}
        returnFocusRef={createButtonRef}
      />

      {showOnboarding ? (
        <EmptyState
          title="No workspaces yet"
          description="A workspace groups the work inside this organization and carries its own members and roles. Every organization is created with one, so an empty list usually means the default was deleted."
          actionLabel={manages ? "Create a workspace" : undefined}
          onAction={manages ? openCreate : undefined}
        />
      ) : (
        <TableScrollFrame className="otari-workspaces-table">
          <DataTable
            mobileLayout="cards"
            ariaLabel="Workspaces"
            columns={columns}
            rows={rows}
            getRowKey={getWorkspaceRowKey}
            isLoading={workspaces.isLoading}
            emptyContent="No workspaces yet."
          />
        </TableScrollFrame>
      )}

      <ConfirmDialog
        isOpen={deleting !== undefined}
        onOpenChange={(open) => {
          if (!open) {
            setDeleting(undefined)
            remove.reset()
          }
        }}
        heading="Delete workspace"
        body={
          <>
            Delete <strong>{deleting?.name}</strong> and its memberships? Usage
            the gateway already recorded is not deleted with it.
          </>
        }
        confirmLabel="Delete workspace"
        isPending={remove.isPending}
        error={remove.error}
        onConfirm={() => {
          if (deleting) {
            remove.mutate(deleting.id, {
              onSuccess: () => setDeleting(undefined),
            })
          }
        }}
      />
    </PageStack>
  )
}

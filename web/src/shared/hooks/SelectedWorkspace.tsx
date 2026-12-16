import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react"

import type { CallerWorkspaceMembership } from "@/client"
import {
  isNoOrganizationError,
  openableWorkspaces,
  useOrganizationContext,
} from "@/shared/api/organizations"

const STORAGE_KEY = "otari.dashboard.selectedWorkspace"

/** A workspace the caller can open. */
export interface OpenableWorkspace {
  workspace_id: string
  name: string
  /**
   * The caller's role as a member of it. Undefined for an organization owner or
   * admin who is not one, and opens it by their organization role alone.
   */
  role: string | undefined
}

interface SelectedWorkspace {
  /** The workspaces the caller can open, in the order the server returned. */
  workspaces: readonly OpenableWorkspace[]
  /**
   * The workspaces the caller is an active member of. `workspaces` is what to
   * list: an organization owner or admin can open more than these. Edition
   * overlays read this field.
   */
  memberships: readonly CallerWorkspaceMembership[]
  /** The selected workspace, or null before the context answers. */
  selected: OpenableWorkspace | null
  select: (workspaceId: string) => void
  /**
   * How many times `select` has been called. A pick of the workspace already
   * selected counts too, so a reader can tell a choice from the selection
   * settling, which changes `selected` without one.
   */
  selections: number
  isLoading: boolean
  /**
   * The context has answered, or its first read failed, so `selected` is final
   * until the caller picks another workspace. Read from this provider rather than
   * from the context query directly: a component subscribed to that query can
   * render a beat before this provider does, and see the workspace still missing.
   * Settled on a failure as `deploymentOperatorAnswer` is, so an outage does not
   * hold a page through the query's retries.
   */
  isSettled: boolean
  /**
   * The context read failed with no answer to fall back on, so `selected` is
   * null because nothing is known, not because the caller can open no
   * workspace. A 404 is the answer that there is no organization, not a failure.
   */
  isUnknown: boolean
}

const Context = createContext<SelectedWorkspace | null>(null)

function readStored(): string | undefined {
  if (typeof window === "undefined") return undefined
  try {
    return window.localStorage.getItem(STORAGE_KEY) ?? undefined
  } catch {
    // Private-mode Safari and a disabled-storage policy both throw here. A
    // remembered workspace is a convenience, so losing it is not worth failing
    // the shell over; the first workspace is picked instead.
    return undefined
  }
}

/**
 * Which workspace the shell is looking at.
 *
 * Seeded from `workspaces` on the organization context, so no extra
 * request is made to render the switcher. The selection is remembered per
 * browser, and falls back to the first workspace when the stored id names one
 * the caller can no longer open (removed from it, or the deployment was
 * rebuilt), which would otherwise leave the switcher pointing at nothing.
 */
export function SelectedWorkspaceProvider({
  children,
}: {
  children: ReactNode
}) {
  const context = useOrganizationContext()
  const workspaces = useMemo(
    () =>
      openableWorkspaces(context.data).map((one) => ({
        ...one,
        role: one.role ?? undefined,
      })),
    [context.data],
  )
  const memberships = useMemo(
    () => context.data?.workspace_memberships ?? [],
    [context.data],
  )
  const [chosen, setChosen] = useState(readStored)
  // The workspace on screen, kept when a refetched list puts another one first.
  // Apart from `chosen`, which may name a new workspace not in the list yet.
  const [shown, setShown] = useState<string | undefined>(undefined)

  const selected = useMemo(() => {
    if (workspaces.length === 0) return null
    return (
      workspaces.find((one) => one.workspace_id === chosen) ??
      workspaces.find((one) => one.workspace_id === shown) ??
      workspaces[0]
    )
  }, [workspaces, chosen, shown])
  if (selected && selected.workspace_id !== shown) {
    setShown(selected.workspace_id)
  }

  // Write the resolved id back, not the chosen one, so a stale stored id is
  // repaired rather than kept and re-resolved on every load.
  useEffect(() => {
    if (!selected) return
    try {
      window.localStorage.setItem(STORAGE_KEY, selected.workspace_id)
    } catch {
      // See readStored: a browser that refuses storage still gets a working
      // switcher, it just forgets the choice between loads.
    }
  }, [selected])

  const [selections, setSelections] = useState(0)
  const select = useCallback((workspaceId: string) => {
    setChosen(workspaceId)
    setSelections((count) => count + 1)
  }, [])

  const isSettled = context.data !== undefined || context.isFetched
  const isUnknown =
    context.data === undefined &&
    context.isError &&
    !isNoOrganizationError(context.error)
  const value = useMemo(
    () => ({
      workspaces,
      memberships,
      selected,
      select,
      selections,
      isLoading: context.isLoading,
      isSettled,
      isUnknown,
    }),
    [
      workspaces,
      memberships,
      selected,
      select,
      selections,
      context.isLoading,
      isSettled,
      isUnknown,
    ],
  )

  return <Context.Provider value={value}>{children}</Context.Provider>
}

// What a caller outside the provider sees. Not an error: "no workspace
// selected" is a real state inside the shell too (a caller who can open none),
// and every consumer already handles it by falling back to the deployment-wide
// view. A page rendered on its own therefore behaves like one whose switcher has
// nothing to offer, rather than crashing.
const NO_WORKSPACE: SelectedWorkspace = {
  workspaces: [],
  memberships: [],
  selected: null,
  select: () => {},
  selections: 0,
  isLoading: false,
  isSettled: true,
  isUnknown: false,
}

export function useSelectedWorkspace(): SelectedWorkspace {
  return useContext(Context) ?? NO_WORKSPACE
}

/**
 * The workspace a read narrows to: the selected one's id, `""` for a caller
 * with no workspace (the whole reach), or `null` while the selection is not
 * final or could not be read, so a workspace-bound read waits rather than
 * answering unscoped.
 */
export function useNarrowingWorkspace(): string | null {
  const { selected, isSettled, isUnknown } = useSelectedWorkspace()
  if (selected) return selected.workspace_id
  return isSettled && !isUnknown ? "" : null
}

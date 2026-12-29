import type { CallerWorkspaceMembership } from "@/client"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { Tab, TabRow } from "@/design-system/navigation/TabRow"
import { WorkspaceMemorySection } from "@/features/memory/WorkspaceMemorySection"
import { useIsOrganizationManager } from "@/features/organization/access"
import {
  canManage as canManageOrganization,
  canManageWorkspace,
} from "@/features/organization/roles"
import {
  ACCESS_TABS,
  WorkspaceAccessSection,
} from "@/features/workspaces/access/WorkspaceAccessSection"
import { WorkspaceGeneralForm } from "@/features/workspaces/WorkspaceGeneralForm"
import { useOrganizationContext } from "@/shared/api/organizations"
import { useWorkspaces } from "@/shared/api/workspaces"
import { BackLink } from "@/shared/components/BackLink"
import { useUrlState } from "@/shared/helpers/urlState"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useSurfaces } from "@/shared/hooks/useDeployment"

// Each capability is a tab of its own rather than a section of one long tab,
// so everything a workspace can be given is named in the tab row.
const TABS = [{ id: "general", label: "General" }, ...ACCESS_TABS]
// Shown only where the deployment offers memory.
const MEMORY_TAB = { id: "memory", label: "Memory" }

const URL_DEFAULTS = { tab: "general" }

function asTab(value: string, tabs: readonly { id: string }[]): string {
  return tabs.find((tab) => tab.id === value)?.id ?? "general"
}

/**
 * One workspace's own page: its settings, and what it may use.
 *
 * The switcher's workspace is reached from the settings rail, whose rows stand
 * in for the tabs; any other is opened from the Workspaces list and keeps them.
 * The tab is held in the URL either way. Which workspace is a prop rather than
 * read from the router, so a test can hand it one without a route tree.
 */
export function WorkspaceDetailPage({ workspaceId }: { workspaceId: string }) {
  const workspaces = useWorkspaces()
  const context = useOrganizationContext()
  const url = useUrlState(URL_DEFAULTS)
  const hasSurface = useSurfaces()
  const tabs = hasSurface("memory") ? [...TABS, MEMORY_TAB] : TABS
  const tab = asTab(url.get("tab"), tabs)
  const { selected, isSettled } = useSelectedWorkspace()
  const isSelected = selected?.workspace_id === workspaceId
  const workspace = (workspaces.data ?? []).find(
    (row) => row.id === workspaceId,
  )

  // A workspace's own owner or admin may open this page but not the list,
  // which is an organization owner's or admin's.
  const isManager = useIsOrganizationManager()
  const back = isManager ? (
    <BackLink to="/workspaces" label="Workspaces" />
  ) : null

  // Before the selection settles, neither mode is known.
  if (workspace === undefined || !isSettled) {
    if (workspaces.isPending || !isSettled)
      return <PageLoading label="Loading workspace…" />
    return (
      <PageStack>
        {back}
        <ErrorBanner error={workspaces.error} />
        {workspaces.error ? null : (
          <EmptyState
            title="Workspace not found"
            description="It may have been deleted, or it belongs to an organization you are not acting in."
          />
        )}
      </PageStack>
    )
  }

  // The caller's own role here, which is what lets a workspace admin who does
  // not manage the organization change this workspace.
  const role = context.data?.workspace_memberships?.find(
    (membership) => membership.workspace_id === workspace.id,
  )?.role
  const canManage = canManageWorkspace(context.data, role)
  const membership: CallerWorkspaceMembership = {
    workspace_id: workspace.id,
    name: workspace.name,
    role: role ?? "",
  }

  return (
    <PageStack>
      {isSelected ? (
        <PageIntro
          title={
            tab === "general"
              ? workspace.name
              : (tabs.find((entry) => entry.id === tab)?.label ??
                workspace.name)
          }
        />
      ) : (
        <>
          {back}
          <PageIntro title={workspace.name} />
          <TabRow>
            {tabs.map((entry) => (
              <Tab
                key={entry.id}
                isActive={tab === entry.id}
                onPress={() => url.patch({ tab: entry.id })}
              >
                {entry.label}
              </Tab>
            ))}
          </TabRow>
        </>
      )}
      {tab === "general" ? (
        <WorkspaceGeneralForm
          key={workspace.id}
          workspace={workspace}
          canManage={canManage}
        />
      ) : tab === MEMORY_TAB.id ? (
        <WorkspaceMemorySection
          workspaceId={workspace.id}
          canManage={canManage}
        />
      ) : (
        <WorkspaceAccessSection
          sectionId={tab}
          workspace={membership}
          canManage={canManage}
          canManageOrganization={canManageOrganization(context.data)}
        />
      )}
    </PageStack>
  )
}

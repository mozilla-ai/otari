import {
  Navigate,
  Outlet,
  useChildMatches,
  useLocation,
  useSearch,
} from "@tanstack/react-router"
import { useState } from "react"
import { EmptyState } from "@/design-system/feedback/EmptyState"
import { PageLoading } from "@/design-system/feedback/PageLoading"
import { useIsMobile } from "@/design-system/hooks/useIsMobile"
import { PageIntro } from "@/design-system/layout/PageIntro"
import { PageStack } from "@/design-system/layout/PageStack"
import { FilterSelect } from "@/design-system/navigation/FilterSelect"
import { ObserveFilterBar } from "@/features/observe/ObserveFilterBar"
import {
  carrySearch,
  OBSERVE_PATHS,
  type ObserveView,
  viewForPath,
} from "@/features/observe/observeSearch"
import { useViewWorkspaceFilter } from "@/features/observe/viewWorkspace"
import { SetupGuide } from "@/features/onboarding/SetupGuide"
import { CreateOrganizationForm } from "@/features/organization/CreateOrganizationForm"
import { UserColumnProvider } from "@/features/users/UserColumnContext"
import { useHostedProviders } from "@/shared/api/hostedProviders"
import { useModels } from "@/shared/api/models"
import { useDeploymentOperator } from "@/shared/api/organizations"
import { useProviders } from "@/shared/api/providers"
import { ViewTabs } from "@/shared/components/ViewTabs"
import type { DashboardSearch } from "@/shared/helpers/search"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"
import { useDeployment, useSurfaces } from "@/shared/hooks/useDeployment"

/**
 * The pathless `_overview` layout over `/`, `/traces` and `/requests`.
 *
 * `/` is Home (`features/home/Home.tsx`, its index route), and the other two
 * are the views of Sessions under one title and tab row. A caller who belongs
 * to no organization gets a page of its own instead, because none of this is
 * scoped to anything for them.
 */
export function OverviewIndex() {
  const going = useLocation({ select: (location) => location.pathname })
  // What the outlet holds, which is not yet the address while a navigation is
  // pending: following the address would rebuild the page being left inside the
  // other one's frame.
  const shown = useChildMatches({ select: ([child]) => child?.pathname })
  const pathname = shown ?? going
  const { answer, isSettled } = useDeploymentOperator()
  const hasNoOrganization = answer === "no-organization"

  if (!isSettled) {
    return <PageLoading />
  }
  if (hasNoOrganization) {
    return <NoOrganizationOverview />
  }
  return (
    <>
      <FirstRequestGuide isOperator={answer !== "not-operator"} />
      {pathname === "/" ? (
        <Outlet />
      ) : isSessionsPath(pathname) ? (
        <SessionsLayout shown={pathname} />
      ) : null}
    </>
  )
}

/**
 * The landing page for a signed-in caller who belongs to no organization.
 *
 * Creating an organization is offered only where signup is open: where it is
 * closed the server refuses a caller with no membership, so the way in is an
 * invitation from an owner, answered from the link it was sent with.
 */
function NoOrganizationOverview() {
  const { open_signup } = useDeployment()
  const [creating, setCreating] = useState(false)
  // Keys the form so each open starts from an empty draft.
  const [creatingCount, setCreatingCount] = useState(0)

  return (
    <PageStack>
      <PageIntro title="Activity" />
      <EmptyState
        title="You're not a member of an organization yet"
        description={
          open_signup
            ? "Ask an owner of an organization to invite you, or create one of your own. An invitation arrives as a link to open."
            : "Ask an owner of an organization to invite you. An invitation arrives as a link to open."
        }
        actionLabel={open_signup ? "Create organization" : undefined}
        onAction={() => {
          setCreatingCount((count) => count + 1)
          setCreating(true)
        }}
      />
      {open_signup ? (
        <CreateOrganizationForm
          key={creatingCount}
          isOpen={creating}
          onClose={() => setCreating(false)}
        />
      ) : null}
    </PageStack>
  )
}

/**
 * The first-request guide, over Home and Sessions. It decides for itself
 * whether to show (a workspace that has never served a request, for someone
 * who can make it serve one), and holds back while there is nothing to call.
 * What counts as something to call depends on who asks: for the operator a
 * provider, configured or hosted, since a hosted one can serve a model its
 * upstream does not list; for anyone else a model in the catalog.
 */
function FirstRequestGuide({ isOperator }: { isOperator: boolean }) {
  const { selected } = useSelectedWorkspace()
  const scope = selected?.workspace_id
  const models = useModels(!isOperator && scope !== undefined, scope)
  const providers = useProviders(isOperator)
  const hosted = useHostedProviders(isOperator)
  const canServeRequests = isOperator
    ? (providers.data?.providers.length ?? 0) +
        (hosted.data?.data?.length ?? 0) >
      0
    : (models.data?.data.length ?? 0) > 0
  return <SetupGuide canServeRequests={canServeRequests} />
}

/**
 * A view of Sessions. `view` is what the shared filter bar reads the tab as;
 * a tab without one has controls of its own and carries no filters across.
 */
interface SessionsTab {
  path: string
  label: string
  surface: string
  view?: ObserveView
}

const TABS: SessionsTab[] = [
  {
    path: OBSERVE_PATHS.sessions,
    label: "Sessions",
    surface: "traces",
    view: "sessions",
  },
  {
    path: OBSERVE_PATHS.requests,
    label: "Requests",
    surface: "usage",
    view: "requests",
  },
]

const hasValue = (value: DashboardSearch[string]) =>
  Array.isArray(value) ? value.length > 0 : Boolean(value)

const isUnder = (pathname: string, path: string) =>
  pathname === path || pathname.startsWith(`${path}/`)

const isSessionsPath = (pathname: string) =>
  TABS.some((tab) => isUnder(pathname, tab.path))

/** Sessions' title and tab row over its views, each its own route. */
function SessionsLayout({ shown }: { shown: string }) {
  const hasSurface = useSurfaces()
  const isMobile = useIsMobile()
  const going = useLocation({ select: (loc) => loc.pathname })
  // Leaving Sessions, the address is no longer a tab. Redirecting it to one
  // would cancel the navigation.
  const pathname = isSessionsPath(going) ? going : shown
  const search = useSearch({ strict: false }) as DashboardSearch
  const workspaceFilter = useViewWorkspaceFilter()
  const tabs = TABS.filter((tab) => hasSurface(tab.surface))
  const current = tabs.find((tab) => isUnder(pathname, tab.path))
  // The filters travel between the two views that share the filter bar, and a
  // workspace a link named to every view.
  const withWorkspace = (next: DashboardSearch | undefined) =>
    search.workspace === undefined
      ? next
      : { ...next, workspace: search.workspace }
  const searchFor = (tab: SessionsTab) =>
    withWorkspace(
      current?.view && tab.view
        ? carrySearch(current.view, tab.view, search)
        : undefined,
    )
  // A view this deployment does not serve opens on the first one it does. A
  // tab with no view has no filters or window to carry, so the landing view
  // opens on its own defaults.
  const landing = tabs[0]
  if (landing && !current) {
    const left = TABS.find((tab) => isUnder(pathname, tab.path))
    return (
      <Navigate
        to={landing.path}
        search={withWorkspace(
          landing.view && left?.view
            ? carrySearch(viewForPath(pathname), landing.view, search)
            : {},
        )}
        replace
      />
    )
  }

  // On a phone an open request or session is a full-width panel, so what it
  // covers leaves the tab order and the accessibility tree.
  const isCovered =
    isMobile && (hasValue(search.request) || hasValue(search.peek))

  return (
    <UserColumnProvider>
      <PageStack>
        <PageIntro
          title="Traces"
          action={
            workspaceFilter ? (
              <div inert={isCovered}>
                <FilterSelect ariaLabel="Workspace" {...workspaceFilter} />
              </div>
            ) : undefined
          }
        />
        {/* One stack item, so no page air opens between the filters and their
          view. */}
        <div>
          <div inert={isCovered}>
            {tabs.length > 1 ? (
              <div className="pb-5">
                <ViewTabs
                  label="Traces views"
                  tabs={tabs.map((tab) => ({
                    to: tab.path,
                    label: tab.label,
                    search: searchFor(tab),
                  }))}
                  current={current?.path ?? ""}
                />
              </div>
            ) : null}
            {current?.view ? (
              <ObserveFilterBar
                view={current.view}
                usageAvailable={hasSurface("usage")}
              />
            ) : null}
          </div>
          <Outlet />
        </div>
      </PageStack>
    </UserColumnProvider>
  )
}

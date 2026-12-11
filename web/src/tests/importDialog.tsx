// The import hub with the OpenRouter dialog open, over a mocked gateway: what
// the dialog's tests drive from Connect through Review to Done.

import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { Link, useLocation, useRouter } from "@tanstack/react-router"
import { screen } from "@testing-library/react"
import type { UserEvent } from "@testing-library/user-event"
import { vi } from "vitest"
import type { ImportPlan } from "@/client"
import { ImportHubPage } from "@/features/accountImport/ImportHubPage"
import { KEY_FIELD_LABEL } from "@/features/accountImport/useConnectStep"
import * as apiClient from "@/shared/api/client"
import { SelectedWorkspaceProvider } from "@/shared/hooks/SelectedWorkspace"
import {
  importPlan,
  importResult,
  REGULAR_TOKEN,
  WORKSPACE_ID,
} from "./accountImport"
import { organizationContext } from "./fixtures"
import { LocationProbe, renderWithRouter } from "./router"

export const IMPORT_ROOT = "/organizations/me/imports/openrouter"

/** Review's main press, whatever inventory its label names. */
export const CREATE = /^Create \d+ (key|limit)/

export interface ImportCall {
  path: string
  body: Record<string, unknown> | undefined
}

/**
 * The gateway the dialog talks to. Each scan after the first reads a plan of
 * its own id unless `plan` says otherwise.
 */
export function mockImportApi({
  plan,
  apply = async () => importResult(),
  role = "owner",
  contextPending = false,
  contextFailures = 0,
  noOrganization = false,
}: {
  plan?: (scan: number) => ImportPlan
  apply?: (body: Record<string, unknown> | undefined) => Promise<unknown>
  role?: "owner" | "member"
  /** Leaves the caller's role unanswered. */
  contextPending?: boolean
  /** How many reads of the caller's organization fail before one answers. */
  contextFailures?: number
  /** Answers that the caller belongs to no organization. */
  noOrganization?: boolean
} = {}): ImportCall[] {
  const calls: ImportCall[] = []
  let scans = 0
  let contextReads = 0
  vi.spyOn(apiClient, "apiFetch").mockImplementation(async (path, init) => {
    const body =
      typeof init?.body === "string"
        ? (JSON.parse(init.body) as Record<string, unknown>)
        : undefined
    calls.push({ path, body })
    if (path === "/organizations/me") {
      if (contextPending) return new Promise(() => {}) as never
      if (noOrganization)
        throw new apiClient.ApiError(404, "Organization not found")
      contextReads += 1
      if (contextReads <= contextFailures)
        throw new apiClient.ApiError(503, "Service unavailable")
      return organizationContext({
        role,
        workspace_memberships: [
          {
            workspace_id: WORKSPACE_ID,
            name: "Default workspace",
            role: "owner",
          },
        ],
      }) as never
    }
    if (path === `${IMPORT_ROOT}/plan`) {
      scans += 1
      if (plan) return plan(scans) as never
      return (
        scans === 1 ? importPlan() : importPlan({ plan_id: `plan_${scans}` })
      ) as never
    }
    if (path === `${IMPORT_ROOT}/apply`) return (await apply(body)) as never
    throw new apiClient.ApiError(404, `Not mocked: ${path}`)
  })
  return calls
}

/** The browser's back button, as far as the router can tell. */
function BrowserBack() {
  const router = useRouter()
  return (
    <button type="button" onClick={() => router.history.back()}>
      Browser back
    </button>
  )
}

/** The query string, which says whether the dialog is open (`getByTestId("search")`). */
function SearchProbe() {
  const location = useLocation()
  return <output data-testid="search">{location.searchStr}</output>
}

/**
 * The hub at `url`, which opens the dialog by default, with `history` behind
 * it for the browser's back button.
 */
export async function renderImportHub({
  url = "/import?source=openrouter",
  history,
}: {
  url?: string
  history?: string[]
} = {}) {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  })
  return renderWithRouter(
    <QueryClientProvider client={client}>
      <SelectedWorkspaceProvider>
        {/* A way off the page, as the sidebar is. */}
        <Link to="/keys">Keys</Link>
        <BrowserBack />
        <ImportHubPage />
        <SearchProbe />
      </SelectedWorkspaceProvider>
    </QueryClientProvider>,
    {
      url,
      history,
      routes: [
        { path: "/keys", element: <LocationProbe /> },
        { path: "/", element: <LocationProbe /> },
      ],
    },
  )
}

/** Paste the key and preview: the dialog lands on Review. */
export async function toReview(user: UserEvent, token = REGULAR_TOKEN) {
  await user.type(
    await screen.findByLabelText(KEY_FIELD_LABEL),
    `${token}{Enter}`,
  )
  await screen.findByText(/^Step 2 of 3/)
}

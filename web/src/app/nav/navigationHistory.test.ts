// @vitest-environment jsdom
import { afterEach, describe, expect, it } from "vitest"
import {
  lastLocation,
  lastSettingsLocation,
  rememberLocation,
} from "./navigationHistory"
import type { NavItem } from "./types"

const WORKSPACE_KEY = "otari.dashboard.lastWorkspaceLocation"
const ORGANIZATION_KEY = "otari.dashboard.lastOrganizationLocation"

// What the shell's own predicate answers for a deployment that publishes every
// surface, which is the ordinary gateway.
const showsEverything = () => true
// And what it answers for one that does not. The predicate is given the entry,
// so a surface is all a test needs to withhold to hide a destination.
const withoutSurface =
  (surface: string) =>
  (item: NavItem): boolean =>
    item.surface !== surface

describe("rail location memory", () => {
  afterEach(() => {
    window.localStorage.clear()
  })

  it("files a destination under the rail that declares it", () => {
    rememberLocation("/keys", showsEverything)
    rememberLocation("/budgets", showsEverything)

    // Two rails, two memories: recording an organization page must not overwrite
    // where you were on the workspace one, which is the whole point.
    expect(lastLocation("workspace", showsEverything)).toEqual({ to: "/keys" })
    expect(lastLocation("organization", showsEverything)).toEqual({
      to: "/budgets",
    })
  })

  it("remembers a nested destination, not just a top-level one", () => {
    // A group's row, so coming back to the rail reopens it rather than the
    // rail's landing page.
    rememberLocation("/organization/web-search-keys", showsEverything)

    expect(lastLocation("organization", showsEverything)).toEqual({
      to: "/organization/web-search-keys",
    })
  })

  it.each(["/people", "/guardrails"])("returns to %s", (path) => {
    rememberLocation(path, showsEverything)

    expect(lastLocation("workspace", showsEverything)).toEqual({ to: path })
  })

  it("remembers a destination with no row under the workspace rail", () => {
    // A page of its own to come back to, as every rail row is.
    rememberLocation("/routing", showsEverything)

    expect(lastLocation("workspace", showsEverything)).toEqual({
      to: "/routing",
    })
  })

  it("remembers which tab of a destination was open", () => {
    // Sessions is one row with a URL per view: coming back reopens the view.
    rememberLocation("/requests", showsEverything)

    expect(lastLocation("workspace", showsEverything)).toEqual({
      to: "/requests",
    })
  })

  it("ignores a path the registry does not declare", () => {
    rememberLocation("/keys", showsEverything)
    rememberLocation("/account", showsEverything)

    // The account page and the 404 splat are not places to return to, so the last real
    // destination stands rather than being replaced by one.
    expect(lastLocation("workspace", showsEverything)).toEqual({ to: "/keys" })
  })

  it("ignores a destination this deployment gates off", () => {
    rememberLocation("/budgets", showsEverything)
    // Registered, and reachable by URL, but the shell answers it with the "not
    // available here" panel. The page someone was just told they cannot have is
    // not the page to send them back to.
    rememberLocation("/settings", withoutSurface("settings"))

    expect(lastLocation("organization", showsEverything)).toEqual({
      to: "/budgets",
    })
  })

  it("drops a stored value that is no longer a destination", () => {
    // A stale entry from an older build, or a hand-edited one. Returning it would
    // send someone to the shell's "not available here" panel.
    window.localStorage.setItem(WORKSPACE_KEY, "/retired-page")

    expect(lastLocation("workspace", showsEverything)).toBeUndefined()
  })

  it("drops a stored value the deployment has since gated off", () => {
    // The half a write-time check cannot cover: the entry was visible when it was
    // stored, and a gateway restarted against a config reporting fewer surfaces
    // changed the answer underneath it.
    //
    // A destination that is still gated, which is the whole point of the case:
    // an unregistered path is dropped by the test above for a different reason,
    // so using one here would keep passing while testing nothing.
    window.localStorage.setItem(ORGANIZATION_KEY, "/workspaces")

    expect(
      lastLocation("organization", withoutSurface("workspaces")),
    ).toBeUndefined()
    expect(lastLocation("organization", showsEverything)).toEqual({
      to: "/workspaces",
    })
  })

  it("remembers a deployment page under its own rail, and only there", () => {
    rememberLocation("/settings", showsEverything)

    expect(lastLocation("deployment", showsEverything)).toEqual({
      to: "/settings",
    })
    expect(lastLocation("workspace", showsEverything)).toBeUndefined()
    expect(lastLocation("organization", showsEverything)).toBeUndefined()
  })

  it("drops a stored value that belongs to the other rail", () => {
    // Both keys are read through the same registry check, so a destination that
    // has since moved rails cannot land you on the wrong one.
    window.localStorage.setItem(ORGANIZATION_KEY, "/keys")

    expect(lastLocation("organization", showsEverything)).toBeUndefined()
  })

  it("answers with nothing before anything has been recorded", () => {
    expect(lastLocation("workspace", showsEverything)).toBeUndefined()
    expect(lastLocation("organization", showsEverything)).toBeUndefined()
  })
})

describe("the Settings landing", () => {
  const WORKSPACE_PAGE = {
    to: "/workspaces/$workspaceId",
    params: { workspaceId: "ws-1" },
    search: { tab: "providers" },
  }

  beforeEach(() => {
    window.localStorage.clear()
  })

  it("is Account the first time", () => {
    expect(lastSettingsLocation(showsEverything, "ws-1")).toEqual({
      to: "/account",
    })
  })

  it.each(["/account", "/budgets", "/settings"] as const)(
    "resumes %s after a detour through the workspace",
    (path) => {
      rememberLocation("/organization/members", showsEverything)
      rememberLocation(path, showsEverything)
      rememberLocation("/keys", showsEverything)

      expect(lastSettingsLocation(showsEverything, "ws-1")).toEqual({
        to: path,
      })
    },
  )

  it("resumes the selected workspace's Memory page", () => {
    rememberLocation("/workspaces/ws-1", showsEverything, {
      workspaceId: "ws-1",
      tab: "memory",
    })

    expect(lastSettingsLocation(showsEverything, "ws-1")).toEqual({
      ...WORKSPACE_PAGE,
      search: { tab: "memory" },
    })
  })

  it("resumes the selected workspace's page, but not under another workspace", () => {
    rememberLocation("/workspaces/ws-1", showsEverything, {
      workspaceId: "ws-1",
      tab: "providers",
    })

    expect(lastSettingsLocation(showsEverything, "ws-1")).toEqual(
      WORKSPACE_PAGE,
    )
    for (const other of ["ws-2", undefined]) {
      expect(lastSettingsLocation(showsEverything, other)).toEqual({
        to: "/account",
      })
    }
  })

  it("falls back to Account for a page the caller can no longer open", () => {
    rememberLocation("/organization/members", showsEverything)

    expect(
      lastSettingsLocation(withoutSurface("organizations"), "ws-1"),
    ).toEqual({ to: "/account" })
  })

  it("reads the organization page an older build remembered", () => {
    window.localStorage.setItem(ORGANIZATION_KEY, "/budgets")

    expect(lastSettingsLocation(showsEverything, "ws-1")).toEqual({
      to: "/budgets",
    })
  })
})

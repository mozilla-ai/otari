// @vitest-environment jsdom
import { createMemoryHistory, createRouter } from "@tanstack/react-router"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { routeTree } from "@/routeTree.gen"
import { parseSearch, stringifySearch } from "@/shared/helpers/search"
import {
  readRememberedPeriod,
  rememberPeriod,
  searchWithRememberedPeriod,
} from "./rememberedPeriod"

beforeEach(() => {
  localStorage.clear()
})

afterEach(() => {
  vi.restoreAllMocks()
})

describe("remembered period", () => {
  it("reads back what was remembered", () => {
    rememberPeriod("7d")

    expect(readRememberedPeriod()).toBe("7d")
  })

  it("remembers nothing until a period is picked", () => {
    expect(readRememberedPeriod()).toBeUndefined()
  })

  it("ignores a stored value that is not a period Home offers", () => {
    for (const stored of ["90d", "1h", "all", "", "nope"]) {
      localStorage.setItem("otari.home.period", stored)

      expect(readRememberedPeriod()).toBeUndefined()
    }
  })

  it("does not share the Requests and Sessions range", () => {
    localStorage.setItem("otari.observe.range", "7d")

    expect(readRememberedPeriod()).toBeUndefined()
  })

  it("falls back when storage throws on read or write", () => {
    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError")
    })
    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new DOMException("full", "QuotaExceededError")
    })

    expect(() => rememberPeriod("7d")).not.toThrow()
    expect(readRememberedPeriod()).toBeUndefined()
    expect(searchWithRememberedPeriod({})).toBeUndefined()
  })
})

describe("searchWithRememberedPeriod", () => {
  it("adds the remembered period to a search that names none", () => {
    rememberPeriod("today")

    expect(searchWithRememberedPeriod({ by: "people" })).toEqual({
      by: "people",
      period: "today",
    })
  })

  it("opens on the default when nothing is remembered", () => {
    expect(searchWithRememberedPeriod({})).toBeUndefined()
  })

  it("leaves the default alone when that is what was remembered", () => {
    rememberPeriod("30d")

    expect(searchWithRememberedPeriod({})).toBeUndefined()
  })

  it("lets a period in the URL win, even a blank or unknown one", () => {
    rememberPeriod("7d")

    for (const period of ["30d", "3m", "", "90d", "nope"]) {
      expect(searchWithRememberedPeriod({ period })).toBeUndefined()
    }
  })
})

async function open(url: string) {
  const history = createMemoryHistory({ initialEntries: [url] })
  const router = createRouter({
    routeTree,
    history,
    parseSearch,
    stringifySearch,
  })
  await router.load()
  return {
    router,
    path: router.state.location.pathname,
    search: router.state.location.search,
    entries: history.length,
  }
}

describe("opening Activity", () => {
  it("lands on the remembered period before the page mounts, in place", async () => {
    rememberPeriod("7d")

    const landed = await open("/?by=people")

    expect(landed.path).toBe("/")
    expect(landed.search).toEqual({ by: "people", period: "7d" })
    expect(landed.entries).toBe(1)
  })

  it("keeps a link's own period", async () => {
    rememberPeriod("7d")

    expect((await open("/?period=3m")).search).toEqual({ period: "3m" })
  })

  it("leaves Requests and Sessions to their own memory", async () => {
    rememberPeriod("7d")

    expect((await open("/requests")).search).toEqual({})
    expect((await open("/traces")).search).toEqual({})
  })

  it("opens on the default with nothing remembered or storage blocked", async () => {
    expect((await open("/")).search).toEqual({})

    vi.spyOn(Storage.prototype, "getItem").mockImplementation(() => {
      throw new DOMException("blocked", "SecurityError")
    })
    expect((await open("/")).search).toEqual({})
  })

  it("leaves a search change on the open page alone, whatever another tab stored", async () => {
    const { router } = await open("/")
    expect(router.state.location.search).toEqual({})

    rememberPeriod("7d")
    await router.navigate({ to: "/", search: { by: "models" } })

    expect(router.state.location.search).toEqual({ by: "models" })
  })

  it("applies the memory when Activity is entered from another page", async () => {
    rememberPeriod("7d")
    const { router } = await open("/people")

    await router.navigate({ to: "/" })

    expect(router.state.location.search).toEqual({ period: "7d" })
  })
})

import { type RefObject, useEffect, useRef, useState } from "react"

/** The shell's band wrapper, the one element that says a band is up. */
const BANDS_SLOT = "shell-bands"
/** The update-check question's marker, present only while the dialog is open. */
const UPDATE_QUESTION_SLOT = "update-check-prompt"
/** The rail's navigation landmark, which the docked panel shares space with. */
const SIDEBAR_NAV = 'nav[aria-label="Sidebar"]'
/** The panel itself, on screen only once every wait has resolved. */
export const STAR_PROMPT_SLOT = '[data-slot="star-prompt"]'
/** The gap the rail column puts between the nav and the panel. */
const RAIL_GAP_PX = 12

function readMedia(query: string): boolean {
  if (
    typeof window === "undefined" ||
    typeof window.matchMedia !== "function"
  ) {
    return false
  }
  return window.matchMedia(query).matches
}

/** A media query, subscribed, for the decisions CSS cannot make. */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() => readMedia(query))

  useEffect(() => {
    if (
      typeof window === "undefined" ||
      typeof window.matchMedia !== "function"
    ) {
      return
    }
    const list = window.matchMedia(query)
    const onChange = (event: MediaQueryListEvent) => setMatches(event.matches)
    setMatches(list.matches)
    if (list.addEventListener) {
      list.addEventListener("change", onChange)
      return () => list.removeEventListener("change", onChange)
    }
    list.addListener(onChange)
    return () => list.removeListener(onChange)
  }, [query])

  return matches
}

/**
 * Whether any shell band is up.
 *
 * Each band decides alone whether it renders, so there is no shared signal to
 * ask. They share one wrapper in `AppShell` instead, and a nonzero height there
 * means one of them is on screen, including an overlay build's own band that
 * core cannot see.
 */
export function useShellBandUp(): boolean {
  const [up, setUp] = useState(false)

  useEffect(() => {
    const bands = document.querySelector<HTMLElement>(
      `[data-slot="${BANDS_SLOT}"]`,
    )
    if (bands === null) return
    const read = () => setUp(bands.getBoundingClientRect().height > 0)
    read()
    if (typeof ResizeObserver !== "function") return
    const observer = new ResizeObserver(read)
    observer.observe(bands)
    return () => observer.disconnect()
  }, [])

  return up
}

/** Whether the update-check question's dialog is open. */
export function useUpdateQuestionOpen(): boolean {
  const [open, setOpen] = useState(
    () =>
      document.querySelector(`[data-slot="${UPDATE_QUESTION_SLOT}"]`) !== null,
  )

  useEffect(() => {
    const read = () =>
      setOpen(
        document.querySelector(`[data-slot="${UPDATE_QUESTION_SLOT}"]`) !==
          null,
      )
    read()
    if (typeof MutationObserver !== "function") return
    const observer = new MutationObserver(read)
    observer.observe(document.body, { childList: true })
    return () => observer.disconnect()
  }, [])

  return open
}

/**
 * The height the nav's own contents need, which its `scrollHeight` cannot
 * answer: the nav is a `flex-1` scroller, so with room to spare `scrollHeight`
 * is clamped to `clientHeight` and says nothing about how much of it is used.
 * Gaps are counted because they are layout the children's boxes leave out.
 */
function navContentHeight(nav: HTMLElement): number {
  const children = Array.from(nav.children)
  if (children.length === 0) return 0
  const gap = Number.parseFloat(getComputedStyle(nav).rowGap) || 0
  const rows = children.reduce(
    (total, child) => total + child.getBoundingClientRect().height,
    0,
  )
  return rows + gap * (children.length - 1)
}

/**
 * Whether the rail's nav still has room for the panel beside it, read before
 * the panel is in the flow and again after it docks.
 *
 * The two readings answer different questions. Before docking, the nav has not
 * given up the space yet, so its own content is compared against what would be
 * left. Once docked, the nav has already shrunk, so the only honest question is
 * whether it now scrolls, which is what the panel must never cause. The nav's
 * own box does not change when its rows arrive, so a child-list observer reads
 * again when the rail settles.
 *
 * A docked panel that made the nav scroll gives up for the rest of the load: the
 * room it needs is an estimate, and docking again on the same estimate would
 * leave and return every frame. The flag is a module variable so it outlives
 * the docked instance, which a phone-width resize unmounts.
 *
 * A nav that reports no height has not been laid out (a drawer, a test), and
 * there is nothing to overflow, so the panel is allowed.
 */
let overflowedThisLoad = false

/** For tests: a fresh load. */
export function resetNavOverflow(): void {
  overflowedThisLoad = false
}

export function useNavFits(
  enabled: boolean,
  panelHeight: number,
): boolean | undefined {
  const [fits, setFits] = useState<boolean | undefined>(undefined)
  const [overflowed, setOverflowed] = useState(overflowedThisLoad)

  useEffect(() => {
    if (!enabled || overflowed) {
      setFits(undefined)
      return
    }
    const nav = document.querySelector<HTMLElement>(SIDEBAR_NAV)
    if (nav === null) return

    const read = () => {
      if (nav.clientHeight === 0) {
        setFits(true)
        return
      }
      if (document.querySelector(STAR_PROMPT_SLOT) !== null) {
        if (nav.scrollHeight > nav.clientHeight) {
          overflowedThisLoad = true
          setOverflowed(true)
        }
        return
      }
      setFits(
        nav.clientHeight - panelHeight - RAIL_GAP_PX >= navContentHeight(nav),
      )
    }

    read()
    const observers: { disconnect: () => void }[] = []
    if (typeof ResizeObserver === "function") {
      const resize = new ResizeObserver(read)
      resize.observe(nav)
      observers.push(resize)
    }
    // The rail's rows arrive after the shell's first render, and their height
    // does not move the nav's box, so a resize alone never sees them.
    if (typeof MutationObserver === "function") {
      const rows = new MutationObserver(read)
      rows.observe(nav, { childList: true, subtree: true })
      observers.push(rows)
    }
    return () => {
      for (const observer of observers) observer.disconnect()
    }
  }, [enabled, overflowed, panelHeight])

  return overflowed ? false : fits
}

/** How long the dashboard must be quiet before the prompt appears. */
export const IDLE_MS = 5_000

/**
 * Whether the dashboard has been quiet for `IDLE_MS` with its window focused.
 *
 * Every press, key, wheel and touch restarts the timer, and so does the window
 * regaining focus. The timer only counts as idle when `document.hasFocus()` is
 * true at the moment it fires, so a background tab never counts down. Once it
 * has fired, later input changes nothing: the panel stays until Star or Dismiss.
 */
export function useIdle(enabled: boolean): boolean {
  const [idle, setIdle] = useState(false)
  const idleRef = useRef(false)

  useEffect(() => {
    if (!enabled) {
      idleRef.current = false
      setIdle(false)
      return
    }
    let timer: number | undefined
    const arm = () => {
      if (idleRef.current) return
      window.clearTimeout(timer)
      timer = window.setTimeout(() => {
        if (!document.hasFocus()) return
        idleRef.current = true
        setIdle(true)
      }, IDLE_MS)
    }
    arm()
    const inputs = ["pointerdown", "keydown", "wheel", "touchstart"] as const
    for (const type of inputs) {
      window.addEventListener(type, arm, { capture: true, passive: true })
    }
    window.addEventListener("focus", arm)
    return () => {
      window.clearTimeout(timer)
      for (const type of inputs) {
        window.removeEventListener(type, arm, { capture: true })
      }
      window.removeEventListener("focus", arm)
    }
  }, [enabled])

  return idle
}

/** The rendered height of an element, kept current by a ResizeObserver. */
export function useMeasuredHeight(
  ref: RefObject<HTMLElement | null>,
  enabled: boolean,
): number {
  const [height, setHeight] = useState(0)

  useEffect(() => {
    if (!enabled) return
    const element = ref.current
    if (element === null) return
    const read = () =>
      setHeight(Math.round(element.getBoundingClientRect().height))
    read()
    if (typeof ResizeObserver !== "function") return
    const observer = new ResizeObserver(read)
    observer.observe(element)
    return () => observer.disconnect()
  }, [enabled, ref])

  return height
}

/**
 * Keeps the page's end clear of the floating panel.
 *
 * Core publishes its own `--star-prompt-clearance` and leaves
 * `--shell-corner-clearance` to a superset's pinned corner control, so the
 * panel leaving never clears a superset's value. The content area's bottom
 * padding takes the larger of the two.
 *
 * Released when `active` turns false, which is after the exit ends rather than
 * when it starts: dropping the reserve on the first frame would jump the page
 * under a panel that is still on screen.
 */
export function useStarPromptClearance(active: boolean, height: number): void {
  useEffect(() => {
    if (!active) return
    const root = document.documentElement
    root.style.setProperty(
      "--star-prompt-clearance",
      `calc(${height}px + 16px)`,
    )
    return () => {
      root.style.removeProperty("--star-prompt-clearance")
    }
  }, [active, height])
}

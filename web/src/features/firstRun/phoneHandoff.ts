/**
 * The phone's part in the first request: it cannot run one, so it sends the
 * person to a computer, or to the Playground meanwhile.
 *
 * Nothing here dismisses the flow on the server: the next sign-in on a
 * computer opens it at the fork. What the phone remembers is this browser's
 * own, so it does not replay the flow from the top:
 *
 * - **seen** (localStorage): the phone reached "Your next step needs a
 *   computer" once, so a later visit skips the steps before it.
 * - **visit** (sessionStorage): this browser session already showed it, so
 *   the "Welcome back" version shows once per session.
 * - **later** (sessionStorage): the person left it for now, so the app opens
 *   instead for the rest of the session.
 * - **sent** (sessionStorage): the link went out, so the page shows where to
 *   open it rather than the choice again.
 */

import { routeHref } from "@/shared/helpers/appLocation"

const PREFIX = "otari.firstRequest.phone."

type Memory = "seen" | "visit" | "later" | "sent"

function store(memory: Memory): Storage | undefined {
  try {
    return memory === "seen" ? window.localStorage : window.sessionStorage
  } catch {
    return undefined
  }
}

export function remembers(memory: Memory, workspaceId: string): boolean {
  try {
    return store(memory)?.getItem(`${PREFIX}${memory}.${workspaceId}`) === "1"
  } catch {
    return false
  }
}

export function remember(memory: Memory, workspaceId: string): void {
  try {
    store(memory)?.setItem(`${PREFIX}${memory}.${workspaceId}`, "1")
  } catch {
    // A browser that keeps nothing shows the choice again next time.
  }
}

/**
 * The link to send: this dashboard's own address, nothing else in it. After
 * sign-in a computer lands on Activity, where the flow opens at the fork for a
 * workspace that has not sent its first request.
 */
export function resumeLink(): string {
  return new URL(routeHref("/"), window.location.origin).toString()
}

/** Whether this browser offers the system share sheet. */
export function canShare(): boolean {
  return typeof navigator.share === "function"
}

/**
 * Opens the share sheet with the link. `shared` when the person sent it,
 * `cancelled` when they closed the sheet (not an error), `failed` otherwise.
 */
export async function shareLink(): Promise<"shared" | "cancelled" | "failed"> {
  try {
    await navigator.share({
      title: "Finish setting up Otari",
      text: "Open this on your computer to make your first call.",
      url: resumeLink(),
    })
    return "shared"
  } catch (error) {
    return error instanceof DOMException && error.name === "AbortError"
      ? "cancelled"
      : "failed"
  }
}

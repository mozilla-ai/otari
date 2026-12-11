/**
 * What first run remembers while Import from OpenRouter has the page, so the
 * import's way out can hand the operator back to the step they left, or keep
 * first run away for the rest of the session.
 *
 * Both are this browser session's own (sessionStorage), keyed by workspace:
 *
 * - **resume**: the step first run stepped aside from ("models" or "keys"). A
 *   page that opens again starts there rather than at the welcome, or at the
 *   fork when the import connected a provider in the meantime.
 * - **held**: the operator chose Activity on the import's way out, so first
 *   run is not offered over it again in this session.
 */

/** The first-run steps that can open the import. */
export type ResumeStep = "models" | "keys"

const RESUME = "otari.firstRun.resume."
const HELD = "otari.firstRun.held."

function read(key: string): string | null {
  try {
    return window.sessionStorage.getItem(key)
  } catch {
    return null
  }
}

function write(key: string, value: string | undefined): void {
  try {
    if (value === undefined) window.sessionStorage.removeItem(key)
    else window.sessionStorage.setItem(key, value)
  } catch {
    // A browser that keeps nothing starts first run at its beginning.
  }
}

export function rememberResumeStep(workspaceId: string, step: ResumeStep) {
  write(RESUME + workspaceId, step)
}

/** The step to resume at, or `undefined` when first run did not step aside. */
export function readResumeStep(workspaceId: string): ResumeStep | undefined {
  const step = read(RESUME + workspaceId)
  return step === "models" || step === "keys" ? step : undefined
}

export function forgetResumeStep(workspaceId: string) {
  write(RESUME + workspaceId, undefined)
}

/** Keeps first run away for the rest of the session. */
export function holdFirstRun(workspaceId: string) {
  write(HELD + workspaceId, "1")
  forgetResumeStep(workspaceId)
}

/** Lets first run be offered again, for a way out that continues it. */
export function releaseFirstRun(workspaceId: string) {
  write(HELD + workspaceId, undefined)
}

export function isFirstRunHeld(workspaceId: string): boolean {
  return read(HELD + workspaceId) === "1"
}

/**
 * What this browser remembers about the star prompt: whether it has been
 * retired.
 *
 * Read once at mount and written when Star or Dismiss is pressed. Every access
 * is guarded: a browser that refuses storage gets no prompt rather than a prompt
 * that cannot remember being dismissed.
 */

export const STAR_PROMPT_RETIRED_KEY = "otari.starPrompt.retired"

export type Retirement = "starred" | "dismissed"

export interface StoredStarPrompt {
  retired: Retirement | null
}

function parseRetirement(raw: string | null): Retirement | null {
  return raw === "starred" || raw === "dismissed" ? raw : null
}

/** The stored retirement, or null when storage refused the read. */
export function readStoredStarPrompt(): StoredStarPrompt | null {
  try {
    return {
      retired: parseRetirement(localStorage.getItem(STAR_PROMPT_RETIRED_KEY)),
    }
  } catch {
    return null
  }
}

/** Retires the prompt in this browser. A refusal only costs this load. */
export function writeRetirement(value: Retirement): void {
  try {
    localStorage.setItem(STAR_PROMPT_RETIRED_KEY, value)
  } catch {
    // Storage refused: the panel is gone for this load, and may return next time.
  }
}

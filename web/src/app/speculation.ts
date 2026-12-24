let running = 0
let isNavigating = () => false

/** Told of navigations, since one may be waiting on a load begun here. */
export function watchNavigation(isPending: () => boolean) {
  isNavigating = isPending
}

/**
 * Runs a chunk load nobody has asked for yet. A failure is dropped: the click
 * that needs the chunk asks again, and answers for itself.
 */
export async function speculate(load: () => unknown): Promise<void> {
  running += 1
  try {
    await load()
  } catch {
    // Offline, or a deploy replaced the chunk.
  } finally {
    running -= 1
  }
}

/** Whether a chunk failing now may be one nobody asked for. */
export function isSpeculating(): boolean {
  return running > 0 && !isNavigating()
}

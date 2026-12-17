// A choice this browser remembers between visits: where a tab left off, which
// is per browser by nature and the one thing that can be lost with no
// consequence, so every access is best-effort.

/** The stored value, only when `isValid` accepts it. */
export function readRememberedChoice(
  storageKey: string,
  isValid: (value: string) => boolean,
): string | undefined {
  try {
    const value = window.localStorage.getItem(storageKey)
    return value && isValid(value) ? value : undefined
  } catch {
    // A private window or a blocked-storage policy throws.
    return undefined
  }
}

export function rememberChoice(storageKey: string, value: string): void {
  try {
    window.localStorage.setItem(storageKey, value)
  } catch {
    // Quota or a blocked policy: the next visit opens on the default.
  }
}

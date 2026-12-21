// localStorage, best-effort: a private window or blocked storage throws.

/** The stored value, only when `isValid` accepts it. */
export function readRememberedChoice<T extends string>(
  storageKey: string,
  isValid: (value: string) => value is T,
): T | undefined
export function readRememberedChoice(
  storageKey: string,
  isValid: (value: string) => boolean,
): string | undefined
export function readRememberedChoice(
  storageKey: string,
  isValid: (value: string) => boolean,
): string | undefined {
  try {
    const value = window.localStorage.getItem(storageKey)
    return value && isValid(value) ? value : undefined
  } catch {
    return undefined
  }
}

export function rememberChoice(storageKey: string, value: string): void {
  try {
    window.localStorage.setItem(storageKey, value)
  } catch {
    // Quota or a blocked policy.
  }
}

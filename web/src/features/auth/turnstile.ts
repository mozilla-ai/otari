/**
 * Cloudflare Turnstile's script, loaded once and only by a page that renders
 * the widget.
 *
 * Explicit rendering: the script is told not to scan the page, and
 * `TurnstileWidget` renders into its own container, so a deployment that
 * publishes no `turnstile_site_key` never fetches anything from Cloudflare.
 */

export const TURNSTILE_SCRIPT_URL =
  "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit"

/** The action each widget declares, which the gateway checks its token against. */
export type TurnstileAction = "signup" | "resend_verification"

export interface TurnstileRenderOptions {
  sitekey: string
  action: TurnstileAction
  theme: "light" | "dark"
  size: "flexible"
  callback: (token: string) => void
  "expired-callback": () => void
  "error-callback": () => void
  "timeout-callback": () => void
}

/** The part of `window.turnstile` this dashboard calls. */
export interface TurnstileApi {
  render: (
    container: HTMLElement,
    options: TurnstileRenderOptions,
  ) => string | undefined
  remove: (widgetId: string) => void
}

export const TURNSTILE_LOAD_FAILED =
  "The captcha could not be loaded. Check your connection, then reload the page."

let loading: Promise<TurnstileApi> | undefined

export function loadedTurnstile(): TurnstileApi | undefined {
  return (window as Window & { turnstile?: TurnstileApi }).turnstile
}

/** Resolve `window.turnstile`, adding the script to the page the first time it is asked for. */
export function loadTurnstile(): Promise<TurnstileApi> {
  const loaded = loadedTurnstile()
  if (loaded) {
    return Promise.resolve(loaded)
  }
  loading ??= new Promise<TurnstileApi>((resolve, reject) => {
    const script = document.createElement("script")
    script.src = TURNSTILE_SCRIPT_URL
    script.async = true
    script.onload = () => {
      const api = loadedTurnstile()
      if (api) {
        resolve(api)
      } else {
        reject(new Error(TURNSTILE_LOAD_FAILED))
      }
    }
    script.onerror = () => {
      // Forgotten, so a later page can try again rather than inherit the failure.
      loading = undefined
      script.remove()
      reject(new Error(TURNSTILE_LOAD_FAILED))
    }
    document.head.append(script)
  })
  return loading
}

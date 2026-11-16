import { useEffect, useRef, useState } from "react"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { useTheme } from "@/shared/hooks/useTheme"

import { loadTurnstile, type TurnstileAction } from "./turnstile"

/**
 * The Cloudflare Turnstile widget a public auth form carries where the
 * deployment publishes a `turnstile_site_key`.
 *
 * Reports the solved token through `onToken`, and `""` whenever there is none
 * to send (expired, failed, timed out), so the form's submit stays disabled
 * until a fresh one arrives. A token is spent by the gateway's check whether
 * or not the request succeeds, so a form remounts this (a new `key`) after any
 * failed submit to get another.
 *
 * The box reserves the widget's 65px before the script has loaded, so the
 * button below it does not jump when it appears.
 */
export function TurnstileWidget({
  siteKey,
  action,
  onToken,
}: {
  siteKey: string
  action: TurnstileAction
  /** A stable function, such as a state setter: a new one renders the widget again. */
  onToken: (token: string) => void
}) {
  const { resolved } = useTheme()
  const container = useRef<HTMLDivElement>(null)
  const [loadError, setLoadError] = useState<unknown>(null)

  useEffect(() => {
    let isCancelled = false
    let widgetId: string | undefined
    let api: Awaited<ReturnType<typeof loadTurnstile>> | undefined
    const clear = () => onToken("")
    loadTurnstile().then(
      (turnstile) => {
        if (isCancelled || !container.current) {
          return
        }
        api = turnstile
        widgetId = turnstile.render(container.current, {
          sitekey: siteKey,
          action,
          theme: resolved,
          size: "flexible",
          callback: onToken,
          "expired-callback": clear,
          "error-callback": clear,
          "timeout-callback": clear,
        })
      },
      (error: unknown) => {
        if (!isCancelled) {
          setLoadError(error)
        }
      },
    )
    return () => {
      isCancelled = true
      if (api && widgetId !== undefined) {
        api.remove(widgetId)
        // The widget that solved it is gone, so the form no longer holds a token it shows.
        clear()
      }
    }
  }, [siteKey, action, resolved, onToken])

  return (
    <div className="flex flex-col gap-3">
      <div ref={container} className="min-h-[4.0625rem] w-full" />
      <ErrorBanner error={loadError} />
    </div>
  )
}

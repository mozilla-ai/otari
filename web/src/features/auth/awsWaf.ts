/**
 * AWS WAF JavaScript SDK loader and token helper for the signup page.
 *
 * The SDK loads only when deployment bootstrap publishes aws_waf_integration_url.
 * Concurrent calls share one script element and one in-flight promise.
 */

export interface AwsWafIntegrationApi {
  getToken: () => Promise<string>
  fetch?: typeof fetch
}

export interface AwsWafCaptchaOptions {
  apiKey: string
  onSuccess: (wafToken: string) => void
  onError: (error: unknown) => void
}

export interface AwsWafCaptchaApi {
  renderCaptcha: (container: HTMLElement, options: AwsWafCaptchaOptions) => void
}

declare global {
  interface Window {
    AwsWafIntegration?: AwsWafIntegrationApi
    AwsWafCaptcha?: AwsWafCaptchaApi
  }
}

const DEFAULT_TIMEOUT_MS = 8_000

let inflightUrl: string | null = null
let inflightLoad: Promise<boolean> | null = null

export function awsWafScriptUrl(integrationUrl: string): string {
  return `${integrationUrl.replace(/\/+$/, "")}/jsapi.js`
}

function sdkReady(): boolean {
  return typeof window.AwsWafIntegration?.getToken === "function"
}

export function loadAwsWafSdk(
  integrationUrl: string,
  timeoutMs = DEFAULT_TIMEOUT_MS,
): Promise<boolean> {
  if (sdkReady()) {
    return Promise.resolve(true)
  }

  const src = awsWafScriptUrl(integrationUrl)
  if (inflightLoad !== null && inflightUrl === src) {
    return inflightLoad
  }

  inflightUrl = src
  inflightLoad = new Promise<boolean>((resolve) => {
    let settled = false
    let script = document.head.querySelector<HTMLScriptElement>(
      `script[src="${src}"]`,
    )

    const finish = (ok: boolean) => {
      if (settled) {
        return
      }
      settled = true
      window.clearTimeout(timer)
      if (script) {
        script.removeEventListener("load", onLoad)
        script.removeEventListener("error", onError)
        if (!ok) {
          script.remove()
        }
      }
      resolve(ok)
    }

    const onLoad = () => {
      finish(sdkReady())
    }

    const onError = () => {
      finish(false)
    }

    const timer = window.setTimeout(() => {
      finish(false)
    }, timeoutMs)

    if (!script) {
      script = document.createElement("script")
      script.type = "text/javascript"
      script.src = src
      script.async = true
      script.addEventListener("load", onLoad)
      script.addEventListener("error", onError)
      document.head.appendChild(script)
      return
    }

    script.addEventListener("load", onLoad)
    script.addEventListener("error", onError)
  })

  return inflightLoad
}

export async function getAwsWafToken(
  integrationUrl: string,
  timeoutMs = DEFAULT_TIMEOUT_MS,
): Promise<string | null> {
  const loaded = await loadAwsWafSdk(integrationUrl, timeoutMs)
  if (!loaded || !window.AwsWafIntegration?.getToken) {
    return null
  }
  try {
    const token = await window.AwsWafIntegration.getToken()
    return typeof token === "string" && token.length > 0 ? token : null
  } catch {
    return null
  }
}

export function resetAwsWafSdkForTest(): void {
  inflightUrl = null
  inflightLoad = null
}

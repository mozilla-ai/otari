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
const READY_POLL_MS = 50

let inflightUrl: string | null = null
let inflightLoad: Promise<boolean> | null = null

export function awsWafScriptUrl(integrationUrl: string): string {
  return `${integrationUrl.replace(/\/+$/, "")}/jsapi.js`
}

function sdkReady(): boolean {
  return typeof window.AwsWafIntegration?.getToken === "function"
}

function findScript(src: string): HTMLScriptElement | null {
  for (const node of document.head.querySelectorAll("script")) {
    if (node.src === src || node.getAttribute("src") === src) {
      return node
    }
  }
  return null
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
    let pollTimer: number | null = null
    let script = findScript(src)

    const finish = (ok: boolean) => {
      if (settled) {
        return
      }
      settled = true
      window.clearTimeout(timer)
      if (pollTimer !== null) {
        window.clearInterval(pollTimer)
        pollTimer = null
      }
      if (inflightUrl === src) {
        inflightUrl = null
        inflightLoad = null
      }
      if (script) {
        script.removeEventListener("load", onLoad)
        script.removeEventListener("error", onError)
        if (!ok) {
          script.remove()
        }
      }
      resolve(ok)
    }

    const startReadyPoll = () => {
      if (sdkReady()) {
        finish(true)
        return
      }
      if (pollTimer !== null) {
        return
      }
      pollTimer = window.setInterval(() => {
        if (sdkReady()) {
          finish(true)
        }
      }, READY_POLL_MS)
    }

    const onLoad = () => {
      // jsapi.js can register window.AwsWafIntegration asynchronously after
      // the script load event fires, so wait for the global until timeoutMs.
      startReadyPoll()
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
    startReadyPoll()
  })

  return inflightLoad
}

export async function getAwsWafToken(
  integrationUrl: string,
  timeoutMs = DEFAULT_TIMEOUT_MS,
): Promise<string | null> {
  const loaded = await loadAwsWafSdk(integrationUrl, timeoutMs)
  const getToken = window.AwsWafIntegration?.getToken
  if (!loaded || typeof getToken !== "function") {
    return null
  }
  let timer: number | undefined
  try {
    const token = await Promise.race<string | null>([
      getToken(),
      new Promise<null>((resolve) => {
        timer = window.setTimeout(() => resolve(null), timeoutMs)
      }),
    ])
    return typeof token === "string" && token.length > 0 ? token : null
  } catch {
    return null
  } finally {
    if (timer !== undefined) {
      window.clearTimeout(timer)
    }
  }
}

export function resetAwsWafSdkForTest(): void {
  inflightUrl = null
  inflightLoad = null
}

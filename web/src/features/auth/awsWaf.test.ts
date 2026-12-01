import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import {
  awsWafScriptUrl,
  getAwsWafToken,
  loadAwsWafSdk,
  resetAwsWafSdkForTest,
} from "./awsWaf"

const INTEGRATION_URL =
  "https://111111111111.edge.sdk.awswaf.com/111111111111/test/"

beforeEach(() => {
  resetAwsWafSdkForTest()
  document.head.querySelectorAll('script[src*="jsapi.js"]').forEach((node) => {
    node.remove()
  })
  delete window.AwsWafIntegration
  delete window.AwsWafCaptcha
})

afterEach(() => {
  vi.useRealTimers()
  resetAwsWafSdkForTest()
  document.head.querySelectorAll('script[src*="jsapi.js"]').forEach((node) => {
    node.remove()
  })
  delete window.AwsWafIntegration
  delete window.AwsWafCaptcha
})

describe("awsWaf", () => {
  it("builds the jsapi.js URL with or without a trailing slash", () => {
    expect(awsWafScriptUrl(INTEGRATION_URL)).toBe(
      "https://111111111111.edge.sdk.awswaf.com/111111111111/test/jsapi.js",
    )
    expect(awsWafScriptUrl(INTEGRATION_URL.replace(/\/$/, ""))).toBe(
      "https://111111111111.edge.sdk.awswaf.com/111111111111/test/jsapi.js",
    )
  })

  it("loads the script once across concurrent calls and returns a token", async () => {
    const getToken = vi.fn().mockResolvedValue("waf-token-123")
    const first = loadAwsWafSdk(INTEGRATION_URL)
    const second = loadAwsWafSdk(INTEGRATION_URL)

    const scripts = document.head.querySelectorAll('script[src*="jsapi.js"]')
    expect(scripts).toHaveLength(1)

    window.AwsWafIntegration = { getToken }
    scripts[0]?.dispatchEvent(new Event("load"))

    await expect(Promise.all([first, second])).resolves.toEqual([true, true])
    await expect(getAwsWafToken(INTEGRATION_URL)).resolves.toBe("waf-token-123")
    expect(getToken).toHaveBeenCalledTimes(1)
  })

  it("returns null when the script fails to load", async () => {
    const pending = getAwsWafToken(INTEGRATION_URL)
    const script = document.head.querySelector('script[src*="jsapi.js"]')
    script?.dispatchEvent(new Event("error"))

    await expect(pending).resolves.toBeNull()
  })

  it("returns null when loading times out", async () => {
    vi.useFakeTimers()
    const pending = getAwsWafToken(INTEGRATION_URL, 250)
    await vi.advanceTimersByTimeAsync(250)

    await expect(pending).resolves.toBeNull()
  })

  it("waits for AwsWafIntegration to initialize asynchronously after script load", async () => {
    vi.useFakeTimers()
    const getToken = vi.fn().mockResolvedValue("async-token")
    const pending = getAwsWafToken(INTEGRATION_URL, 1_000)

    const script = document.head.querySelector('script[src*="jsapi.js"]')
    script?.dispatchEvent(new Event("load"))

    await vi.advanceTimersByTimeAsync(100)
    window.AwsWafIntegration = { getToken }
    await vi.advanceTimersByTimeAsync(50)

    await expect(pending).resolves.toBe("async-token")
  })

  it("retries loading the script after a transient failure", async () => {
    const first = getAwsWafToken(INTEGRATION_URL)
    const firstScript = document.head.querySelector('script[src*="jsapi.js"]')
    firstScript?.dispatchEvent(new Event("error"))
    await expect(first).resolves.toBeNull()

    const getToken = vi.fn().mockResolvedValue("recovered-token")
    const second = getAwsWafToken(INTEGRATION_URL)
    const secondScript = document.head.querySelector('script[src*="jsapi.js"]')
    expect(secondScript).not.toBeNull()
    window.AwsWafIntegration = { getToken }
    secondScript?.dispatchEvent(new Event("load"))

    await expect(second).resolves.toBe("recovered-token")
  })

  it("returns null when getToken hangs past the timeout", async () => {
    vi.useFakeTimers()
    window.AwsWafIntegration = {
      getToken: vi.fn(() => new Promise<string>(() => {})),
    }

    const pending = getAwsWafToken(INTEGRATION_URL, 250)
    await vi.advanceTimersByTimeAsync(250)

    await expect(pending).resolves.toBeNull()
  })

  it("returns null when getToken throws", async () => {
    window.AwsWafIntegration = {
      getToken: vi.fn().mockRejectedValue(new Error("token failed")),
    }

    await expect(getAwsWafToken(INTEGRATION_URL)).resolves.toBeNull()
  })
})

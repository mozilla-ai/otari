import { useEffect, useRef } from "react"

export function AwsWafCaptcha({
  apiKey,
  onSuccess,
  onError,
}: {
  apiKey: string
  onSuccess: (wafToken: string) => void
  onError: () => void
}) {
  const containerRef = useRef<HTMLElement>(null)
  const onSuccessRef = useRef(onSuccess)
  const onErrorRef = useRef(onError)

  useEffect(() => {
    onSuccessRef.current = onSuccess
    onErrorRef.current = onError
  }, [onSuccess, onError])

  useEffect(() => {
    const container = containerRef.current
    if (!container) {
      return
    }

    const renderCaptcha = window.AwsWafCaptcha?.renderCaptcha
    if (typeof renderCaptcha !== "function") {
      onErrorRef.current()
      return
    }

    try {
      renderCaptcha(container, {
        apiKey,
        onSuccess: (wafToken) => {
          onSuccessRef.current(wafToken)
        },
        onError: () => {
          onErrorRef.current()
        },
      })
    } catch {
      onErrorRef.current()
    }

    return () => {
      container.innerHTML = ""
    }
  }, [apiKey])

  return (
    <section
      ref={containerRef}
      aria-label="Security verification"
      data-testid="aws-waf-captcha"
      className="min-h-16"
    />
  )
}

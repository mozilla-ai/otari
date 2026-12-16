import { useRouterState } from "@tanstack/react-router"
import { type ReactNode, useEffect, useState } from "react"

import { ConnectionStatus } from "@/app/ConnectionStatus"
import { TelemetryIdentity } from "@/app/TelemetryIdentity"
import { FirstRunPage } from "@/features/firstRun/FirstRunPage"
import { MemberPage } from "@/features/firstRun/MemberPage"
import { type Journey, useFirstRunOffer } from "@/features/firstRun/offer"
import type { FinishHow } from "@/features/firstRun/requestFlow"
import { markFirstRunShown } from "@/features/firstRun/shownThisLoad"
import { OWN_KEYS, writeWelcomeAnswer } from "@/features/welcome/welcomeAnswer"

/**
 * Post-sign-in composition seam mounted inside `EntitlementResolver` and above `AppShellChrome`.
 *
 * Renders the default first-run onboarding flow, or an overlay replacement that must keep
 * rendering `children` while resolving and own telemetry identity and connectivity feedback
 * while its step is active. Always import via `@/app/overlayPostSignInGate`.
 */
export function PostSignInGate({ children }: { children: ReactNode }) {
  const pathname = useRouterState({
    select: (router) => router.location.pathname,
  })
  const offer = useFirstRunOffer(pathname)
  // Held once it opens, so the page outlives the reads that opened it (a
  // provider it adds ends the "no provider" offer).
  const [page, setPage] = useState<{
    journey: Journey
    workspaceId: string
    hasProvider: boolean
  } | null>(null)
  // What was true when the page last handed the dashboard back for good. The
  // page opens again only for a different reason: another workspace, or a
  // provider that was not there (someone who left the provider key for later and
  // then added one).
  const [closed, setClosed] = useState<{
    workspaceId: string
    hasProvider: boolean
  } | null>(null)
  const isClosedForThis =
    closed !== null &&
    closed.workspaceId === offer.workspaceId &&
    closed.hasProvider === offer.hasProvider
  if (
    page === null &&
    offer.isOffered &&
    offer.journey &&
    offer.workspaceId &&
    !isClosedForThis
  ) {
    setPage({
      journey: offer.journey,
      workspaceId: offer.workspaceId,
      hasProvider: offer.hasProvider,
    })
  }
  const isOpen = page !== null
  useEffect(() => {
    if (isOpen) markFirstRunShown()
  }, [isOpen])
  if (page === null) return <>{children}</>

  const finish = (how?: FinishHow) => {
    // Finished for good, so no later visit from this browser opens the page
    // again. A phone that left for the session asks again in the next one, and
    // one that only stepped aside is offered the page again on Activity.
    if (how === undefined) writeWelcomeAnswer(new Date().toISOString())
    if (how !== "aside") {
      setClosed({
        workspaceId: page.workspaceId,
        hasProvider: offer.hasProvider,
      })
    }
    setPage(null)
  }
  return (
    <>
      <TelemetryIdentity />
      <ConnectionStatus />
      {page.journey === "operator" ? (
        <FirstRunPage
          key={page.workspaceId}
          workspaceId={page.workspaceId}
          hasProvider={page.hasProvider}
          onFinish={finish}
          onOwnKeysLater={() => {
            writeWelcomeAnswer(OWN_KEYS)
            setClosed({
              workspaceId: page.workspaceId,
              hasProvider: offer.hasProvider,
            })
            setPage(null)
          }}
        />
      ) : (
        <MemberPage
          key={page.workspaceId}
          workspaceId={page.workspaceId}
          joins={page.journey === "member"}
          onFinish={finish}
        />
      )}
    </>
  )
}

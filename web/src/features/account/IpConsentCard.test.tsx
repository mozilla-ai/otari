import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import type { CallerIdentity } from "@/client"
import { IpConsentCard } from "@/features/account/IpConsentCard"
import * as apiClient from "@/shared/api/client"
import { DeploymentProvider } from "@/shared/hooks/useDeployment"
import { bootstrap, organizationContext } from "@/tests/fixtures"
import { AppProviders } from "@/tests/providers"

const CALLER: CallerIdentity = {
  user_id: "33333333-3333-3333-3333-333333333333",
  email: "ada@example.com",
  full_name: "Ada",
  has_password: true,
  claims_deployment: false,
  signs_in_with_a_provider: false,
  ip_consented_at: null,
}

/** The transport, answering the context read and recording each consent write. */
function mockApi(initial: CallerIdentity = CALLER) {
  const sent: unknown[] = []
  let caller = initial
  vi.spyOn(apiClient, "apiFetch").mockImplementation(
    async (path: string, init?: RequestInit) => {
      if (path === "/organizations/me") {
        return organizationContext({ caller }) as never
      }
      if (path === "/auth/profile/ip-consent") {
        const body = JSON.parse(String(init?.body)) as { consent: boolean }
        sent.push(body)
        caller = {
          ...caller,
          ip_consented_at: body.consent ? "2026-12-15T12:00:00Z" : null,
        }
        return caller as never
      }
      throw new Error(`unexpected request: ${path}`)
    },
  )
  return sent
}

function renderCard(ipConsentProviders: string[]) {
  return render(
    <AppProviders>
      <DeploymentProvider
        value={bootstrap({ ip_consent_providers: ipConsentProviders })}
      >
        <IpConsentCard />
      </DeploymentProvider>
    </AppProviders>,
  )
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("IpConsentCard", () => {
  it("is absent where no provider needs the consent", () => {
    mockApi()
    renderCard([])

    expect(screen.queryByRole("checkbox")).toBeNull()
  })

  it("gives the consent and withdraws it again", async () => {
    const sent = mockApi()
    const user = userEvent.setup()
    renderCard(["openai"])

    const box = await screen.findByRole("checkbox", { name: /OpenAI models/ })
    await waitFor(() => expect(box).toBeEnabled())
    expect(box).not.toBeChecked()

    await user.click(box)
    await waitFor(() => expect(box).toBeChecked())
    await waitFor(() => expect(box).toBeEnabled())
    await user.click(box)
    await waitFor(() => expect(box).not.toBeChecked())

    expect(sent).toEqual([{ consent: true }, { consent: false }])
  })

  it("still lets a stored address be erased once no provider needs the consent", async () => {
    const sent = mockApi({ ...CALLER, ip_consented_at: "2026-12-15T12:00:00Z" })
    const user = userEvent.setup()
    renderCard([])

    const box = await screen.findByRole("checkbox", {
      name: /stores my IP address/,
    })
    await waitFor(() => expect(box).toBeEnabled())
    await user.click(box)

    await waitFor(() => expect(box).not.toBeInTheDocument())
    expect(sent).toEqual([{ consent: false }])
  })
})

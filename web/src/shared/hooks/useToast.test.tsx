import { act, fireEvent, render, screen, within } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { ToastProvider, useToast } from "@/shared/hooks/useToast"

function Raise() {
  const toast = useToast()
  return (
    <button
      type="button"
      onClick={() => toast.show({ title: "Key disabled", durationMs: 0 })}
    >
      Raise
    </button>
  )
}

const inList = () => within(screen.getByRole("list"))

describe("ToastProvider", () => {
  it("lets any descendant raise a toast", () => {
    render(
      <ToastProvider>
        <Raise />
      </ToastProvider>,
    )
    fireEvent.click(screen.getByRole("button", { name: "Raise" }))
    expect(inList().getByText("Key disabled")).toBeInTheDocument()
  })

  it("lets go of every toast when the session changes", () => {
    const { rerender } = render(
      <ToastProvider session>
        <Raise />
      </ToastProvider>,
    )
    fireEvent.click(screen.getByRole("button", { name: "Raise" }))
    rerender(
      <ToastProvider session={false}>
        <Raise />
      </ToastProvider>,
    )
    expect(inList().getByText("Key disabled").closest("li")).toHaveAttribute(
      "data-leaving",
    )
  })

  it("ignores a show handed out before the session changed", () => {
    let stale: ReturnType<typeof useToast> | undefined
    function Hold() {
      const toast = useToast()
      stale ??= toast
      return null
    }
    const { rerender } = render(
      <ToastProvider session>
        <Hold />
      </ToastProvider>,
    )
    rerender(
      <ToastProvider session={false}>
        <Hold />
      </ToastProvider>,
    )
    // Signed back in: the same flag, a different session.
    rerender(
      <ToastProvider session>
        <Hold />
        <Raise />
      </ToastProvider>,
    )
    act(() => {
      stale?.show({ title: "Account deactivated" })
    })
    expect(screen.queryByText("Account deactivated")).toBeNull()
    // A handle from the new session still works.
    fireEvent.click(screen.getByRole("button", { name: "Raise" }))
    expect(inList().getByText("Key disabled")).toBeInTheDocument()
  })

  it("refuses a caller outside the provider", () => {
    expect(() => render(<Raise />)).toThrow(/within a ToastProvider/)
  })
})

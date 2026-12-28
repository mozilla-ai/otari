import { act, render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { afterEach, describe, expect, it, vi } from "vitest"

import { AppearanceCard } from "@/features/account/AppearanceCard"
import { STORAGE_KEY, ThemeProvider } from "@/shared/hooks/useTheme"

/** A system preference the test can flip while the card is mounted. */
function mockSystemTheme(dark: boolean) {
  let listener: ((event: { matches: boolean }) => void) | undefined
  vi.stubGlobal(
    "matchMedia",
    vi.fn().mockReturnValue({
      matches: dark,
      addEventListener: (
        _type: string,
        next: (event: { matches: boolean }) => void,
      ) => {
        listener = next
      },
      removeEventListener: () => {},
    }),
  )
  return (next: boolean) => act(() => listener?.({ matches: next }))
}

function renderCard() {
  render(
    <ThemeProvider>
      <AppearanceCard />
    </ThemeProvider>,
  )
}

const light = () => screen.getByRole("radio", { name: "Light" })
const dark = () => screen.getByRole("radio", { name: "Dark" })

describe("AppearanceCard", () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    window.localStorage.clear()
    document.documentElement.removeAttribute("data-theme")
    document.documentElement.classList.remove("dark")
  })

  it("shows the theme already chosen over the system one", () => {
    mockSystemTheme(false)
    window.localStorage.setItem(STORAGE_KEY, "dark")
    renderCard()

    expect(dark()).toBeChecked()
    expect(light()).not.toBeChecked()
  })

  it("switches the theme and remembers it", async () => {
    mockSystemTheme(false)
    renderCard()

    await userEvent.click(dark())
    expect(dark()).toBeChecked()
    expect(document.documentElement).toHaveAttribute("data-theme", "dark")
    expect(window.localStorage.getItem(STORAGE_KEY)).toBe("dark")

    await userEvent.click(light())
    expect(light()).toBeChecked()
    expect(window.localStorage.getItem(STORAGE_KEY)).toBe("light")
  })

  it("follows the operating system until someone chooses", async () => {
    const setSystemDark = mockSystemTheme(true)
    renderCard()

    expect(dark()).toBeChecked()
    setSystemDark(false)
    expect(light()).toBeChecked()
    expect(window.localStorage.getItem(STORAGE_KEY)).toBeNull()

    await userEvent.click(dark())
    setSystemDark(true)
    setSystemDark(false)
    expect(dark()).toBeChecked()
  })

  it("keeps the system theme once someone presses it", async () => {
    const setSystemDark = mockSystemTheme(false)
    renderCard()

    await userEvent.click(light())
    expect(window.localStorage.getItem(STORAGE_KEY)).toBe("light")
    setSystemDark(true)
    expect(light()).toBeChecked()
  })
})

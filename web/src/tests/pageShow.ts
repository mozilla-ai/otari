import { act } from "@testing-library/react"

/** A `pageshow`, which jsdom does not model: `persisted` marks a back/forward cache restore. */
export function pageShow(persisted: boolean) {
  const event = new Event("pageshow")
  Object.defineProperty(event, "persisted", { value: persisted })
  act(() => {
    window.dispatchEvent(event)
  })
}

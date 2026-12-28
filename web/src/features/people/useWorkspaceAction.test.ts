// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { useWorkspaceAction } from "@/features/people/useWorkspaceAction"

describe("useWorkspaceAction", () => {
  it("holds a subject for the workspace it was opened in", () => {
    const { result } = renderHook(() => useWorkspaceAction<string>("ws-a"))
    act(() => result.current[1]("Wei"))
    expect(result.current[0]).toBe("Wei")
    act(() => result.current[2]())
    expect(result.current[0]).toBeUndefined()
  })

  it("closes when the selected workspace changes, and stays closed", () => {
    const { result, rerender } = renderHook(
      ({ workspaceId }) => useWorkspaceAction<string>(workspaceId),
      { initialProps: { workspaceId: "ws-a" as string | undefined } },
    )
    act(() => result.current[1]("Wei"))
    rerender({ workspaceId: "ws-b" })
    expect(result.current[0]).toBeUndefined()
    // Back to the first workspace: the action does not come back with it.
    rerender({ workspaceId: "ws-a" })
    expect(result.current[0]).toBeUndefined()
  })

  it("opens nothing with no workspace selected", () => {
    const { result } = renderHook(() => useWorkspaceAction<string>(undefined))
    act(() => result.current[1]("Wei"))
    expect(result.current[0]).toBeUndefined()
  })
})

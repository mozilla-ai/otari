// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { useDirtyGuard } from "@/design-system/feedback/useDirtyGuard"

describe("useDirtyGuard", () => {
  const guard = (props: { isPending?: boolean; isCloseBlocked?: boolean }) => {
    const onOpenChange = vi.fn()
    const { result } = renderHook(() =>
      useDirtyGuard({
        isOpen: true,
        onOpenChange,
        isDirty: true,
        isPending: props.isPending ?? false,
        isCloseBlocked: props.isCloseBlocked,
      }),
    )
    return { result, onOpenChange }
  }

  it("refuses every close, Discard included, while the owner blocks closing", () => {
    const { result, onOpenChange } = guard({ isCloseBlocked: true })
    act(() => result.current.requestClose())
    act(() => result.current.discard())
    expect(result.current.isGuarding).toBe(false)
    expect(onOpenChange).not.toHaveBeenCalled()
  })

  it("refuses Discard while a submit is in flight", () => {
    const { result, onOpenChange } = guard({ isPending: true })
    act(() => result.current.discard())
    expect(onOpenChange).not.toHaveBeenCalled()
  })

  it("closes on Discard otherwise", () => {
    const { result, onOpenChange } = guard({})
    act(() => result.current.requestClose())
    expect(result.current.isGuarding).toBe(true)
    act(() => result.current.discard())
    expect(onOpenChange).toHaveBeenCalledWith(false)
  })
})

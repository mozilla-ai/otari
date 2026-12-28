import { useLayoutEffect, useRef, useState } from "react"

/** An element's size, read as it mounts so nothing is painted at none first. */
export function useSize() {
  const [size, setSize] = useState({ width: 0, height: 0 })
  const ref = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const element = ref.current
    if (!element) return
    const read = ({ width, height }: { width: number; height: number }) =>
      setSize({ width: Math.round(width), height: Math.round(height) })
    read(element.getBoundingClientRect())
    const observer = new ResizeObserver(([entry]) => read(entry.contentRect))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return [size, ref] as const
}

import type { ReactNode } from "react"

/**
 * The gutter grows with the window to hold the page to a width. Only its outer
 * edges have that: between two columns there is never more than the least of it.
 */
export const PADS =
  "[--pad:var(--gutter)] [--in:min(var(--gutter),1.5rem)] [--out:calc(var(--pad)-var(--in))]"

/** The page's two bands of charts. The page that is still loading has the same ones. */
export function Bands({
  main,
  beside,
  small,
}: {
  main: ReactNode
  beside: ReactNode
  small: ReactNode
}) {
  return (
    <>
      <div className="grid border-b border-border @min-[60rem]:grid-cols-[calc(var(--out)+(100%-2*var(--out))*2/3)_minmax(0,1fr)]">
        <section
          aria-label="Spending"
          className="flex min-w-0 flex-col px-(--pad) pt-5 pb-4 @min-[60rem]:pr-(--in)"
        >
          {main}
        </section>
        <div className="flex min-w-0 flex-col gap-6 border-border px-(--pad) pt-5 pb-4 @max-[60rem]:border-t @min-[60rem]:border-l @min-[60rem]:pl-(--in)">
          {beside}
        </div>
      </div>
      <div className="grid divide-border border-b border-border @max-[60rem]:divide-y @min-[60rem]:grid-cols-[calc(var(--out)+(100%-2*var(--out))/3)_calc((100%-2*var(--out))/3)_minmax(0,1fr)] @min-[60rem]:divide-x">
        {small}
      </div>
    </>
  )
}

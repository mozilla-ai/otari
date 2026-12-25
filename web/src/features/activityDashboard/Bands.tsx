import type { ReactNode } from "react"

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
      <div className="grid border-b border-border @min-[60rem]:grid-cols-3">
        <section
          aria-label="Spending"
          className="flex min-w-0 flex-col px-(--pad) pt-5 pb-4 @min-[60rem]:col-span-2"
        >
          {main}
        </section>
        <div className="flex min-w-0 flex-col gap-6 border-border px-(--pad) pt-5 pb-4 max-[60rem]:border-t @min-[60rem]:border-l">
          {beside}
        </div>
      </div>
      <div className="grid divide-border border-b border-border max-[60rem]:divide-y @min-[60rem]:grid-cols-3 @min-[60rem]:divide-x">
        {small}
      </div>
    </>
  )
}

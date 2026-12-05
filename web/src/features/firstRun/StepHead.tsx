import { type ReactNode, useEffect, useRef } from "react"

/**
 * A step's heading and its one sentence. The heading is the page's `h1`, and
 * takes focus as its step arrives so a screen reader hears where it is,
 * unless the step puts focus in a field of its own.
 */
export function StepHead({
  title,
  sentence,
  isLarge = false,
  takesFocus = true,
}: {
  title: ReactNode
  sentence?: ReactNode
  /** The welcome's headline size, where the moment is the page. */
  isLarge?: boolean
  takesFocus?: boolean
}) {
  const heading = useRef<HTMLHeadingElement>(null)
  useEffect(() => {
    if (takesFocus) heading.current?.focus({ preventScroll: true })
  }, [takesFocus])
  return (
    <div className="flex flex-col items-center gap-2 text-center">
      <h1
        ref={heading}
        tabIndex={-1}
        className={`${isLarge ? "text-display" : "text-display-sub"} text-balance outline-none`}
      >
        {title}
      </h1>
      {sentence ? (
        <p className="text-body text-subtle text-pretty">{sentence}</p>
      ) : null}
    </div>
  )
}

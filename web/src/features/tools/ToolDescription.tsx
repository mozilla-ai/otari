import { useRef, useState } from "react"
import { Tooltip, TooltipTrigger } from "react-aria-components"

export function ToolDescription({ text }: { text: string }) {
  const preview = useRef<HTMLSpanElement>(null)
  const [open, setOpen] = useState(false)
  return (
    <span
      ref={preview}
      className="text-caption line-clamp-2 whitespace-pre-line [overflow-wrap:anywhere] group-data-[focus-visible]:line-clamp-none group-focus-visible:line-clamp-none pointer-coarse:line-clamp-none"
      onPointerEnter={({ currentTarget }) => {
        setOpen(
          currentTarget.scrollHeight > currentTarget.clientHeight ||
            currentTarget.scrollWidth > currentTarget.clientWidth,
        )
      }}
      onPointerLeave={() => setOpen(false)}
    >
      {text}
      {open ? (
        <TooltipTrigger isOpen onOpenChange={setOpen}>
          <Tooltip
            triggerRef={preview}
            placement="bottom"
            shouldFlip={false}
            offset={0}
            className="max-h-[40vh] max-w-[min(28rem,90vw)] overflow-y-auto border border-control-border bg-surface px-3 py-2 text-sm whitespace-pre-wrap [overflow-wrap:anywhere] shadow-md"
          >
            {text}
          </Tooltip>
        </TooltipTrigger>
      ) : null}
    </span>
  )
}

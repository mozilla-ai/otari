import { buttonVariants } from "@heroui/react"
import type { MouseEvent as ReactMouseEvent } from "react"
import { useRef, useState } from "react"
import { FiStar, FiX } from "react-icons/fi"
import { IconButton } from "@/design-system/actions/IconButton"
import { focusAfterRemoval, playExit } from "@/features/starPrompt/exit"
import {
  useMeasuredHeight,
  useStarPromptClearance,
} from "@/features/starPrompt/shellWaits"
import { type BurstOrigin, celebrateStar } from "@/features/starPrompt/starPop"
import {
  type StarPromptMode,
  useStarPrompt,
} from "@/features/starPrompt/useStarPrompt"
import { GITHUB_URL } from "@/shared/helpers/community"
import { prefersReducedMotion } from "@/shared/hooks/usePrefersReducedMotion"

/** The quiet beat between the moment and the panel leaving. */
const HOLD_MS = 350

function wait(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms))
}

const PANEL = "flex flex-col gap-3 border border-control-border bg-surface p-3"
// The rail docks it in the column's flow, between the nav and the budget.
const DOCKED = `${PANEL} relative shrink-0`
// A phone floats it over the page, clear of the gutter and the home indicator.
const FLOATING = `${PANEL} fixed inset-x-4 bottom-[max(16px,env(safe-area-inset-bottom))] z-30`

export interface StarPromptProps {
  mode: StarPromptMode
  /** The rail has no room for it at 72px. */
  isCollapsed?: boolean
  /** The phone floats it over Activity alone. */
  isActivityRoute?: boolean
  /** The mobile drawer covers it, so it leaves the tab order with the page. */
  inert?: boolean
}

/**
 * Asks a returning person to star Otari on GitHub, once per browser.
 *
 * Docked at the foot of the rail on a desk, floating over the page on a phone.
 * It shows once the person has sent five requests of their own and the
 * dashboard has been quiet for five seconds, and never again once Star or
 * Dismiss is pressed. Nothing it waits for retires it: the next load offers it
 * again.
 */
export function StarPrompt({
  mode,
  isCollapsed = false,
  isActivityRoute = true,
  inert,
}: StarPromptProps) {
  const panelRef = useRef<HTMLElement>(null)
  // One press owns the exit. The panel stays mounted while it leaves, so a
  // second click would otherwise start a second burst and a second tab.
  const leavingRef = useRef(false)
  const [isGone, setIsGone] = useState(false)
  const [isStarred, setIsStarred] = useState(false)
  const prompt = useStarPrompt({ mode, isCollapsed, isActivityRoute })
  const isFloating = mode === "floating"
  const height = useMeasuredHeight(panelRef, isFloating && prompt.isEligible)
  useStarPromptClearance(isFloating && prompt.isEligible && !isGone, height)

  if (!prompt.isEligible || isGone) return null

  // The moment, the quiet beat after it, and the exit: the panel stays still
  // through all three, so the page does not jump under it.
  const leave = async (burstFrom?: BurstOrigin) => {
    if (!prefersReducedMotion()) {
      if (burstFrom !== undefined) {
        await celebrateStar(panelRef.current, burstFrom)
        await wait(HOLD_MS)
      }
    }
    await playExit(panelRef.current)
    focusAfterRemoval(mode, panelRef.current)
    setIsGone(true)
  }

  const dismiss = () => {
    if (leavingRef.current) return
    leavingRef.current = true
    prompt.retire("dismissed")
    void leave()
  }

  const star = (event: ReactMouseEvent<HTMLAnchorElement>) => {
    // A middle click opens GitHub too, so it counts as Star.
    if (event.type === "auxclick" && event.button !== 1) return
    if (leavingRef.current) {
      // Already on its way to GitHub: no second tab.
      event.preventDefault()
      return
    }
    leavingRef.current = true
    const {
      left,
      top,
      width,
      height: anchorHeight,
    } = event.currentTarget.getBoundingClientRect()
    prompt.retire("starred")
    setIsStarred(true)
    void leave({ left, top, width, height: anchorHeight })
  }

  return (
    <section
      ref={panelRef}
      aria-label="Star Otari on GitHub"
      data-slot="star-prompt"
      className={isFloating ? FLOATING : DOCKED}
      inert={inert}
    >
      {/* `pr-10` keeps both lines clear of the close control's 44px fill. */}
      <div className="flex flex-col gap-0.5 pr-10">
        <h2 className="text-title">Enjoying Otari?</h2>
        <p className="text-caption [text-wrap:pretty]">
          It’s open source. A star on GitHub helps other teams find it.
        </p>
      </div>
      <IconButton
        label="Dismiss"
        variant="ghost"
        size="sm"
        isIconOnly
        // The ring is drawn inside the hairline, and HeroUI's own box-shadow
        // ring is turned off rather than layered under it.
        className="absolute top-0.5 right-0 focus-visible:otari-focus-ring-inset data-[focus-visible=true]:[box-shadow:none]"
        onPress={dismiss}
      >
        <FiX aria-hidden className="size-4" />
      </IconButton>
      <a
        href={GITHUB_URL}
        target="_blank"
        rel="noopener noreferrer"
        onClick={star}
        onAuxClick={star}
        className={`${buttonVariants({ size: "sm", variant: "primary" })} w-full min-h-8 pointer-coarse:min-h-11 gap-1.5`}
      >
        <FiStar
          aria-hidden
          className="h-3.5 w-3.5 shrink-0"
          fill={isStarred ? "currentColor" : undefined}
        />{" "}
        Star on GitHub <span className="sr-only">(opens in a new tab)</span>
      </a>
    </section>
  )
}

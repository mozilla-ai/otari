import { type ReactNode, useRef, useState } from "react"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { ProductMark } from "@/design-system/ProductMark"
import { useLandingTransition } from "@/features/onboarding/setupTransition"
import { usePrefersReducedMotion } from "@/shared/hooks/usePrefersReducedMotion"
import { BackControl } from "./BackControl"
import { LandingPhaseContext, useLandingPhase } from "./landingPhase"
import { StepDots } from "./StepDots"

/**
 * Which way the last step change went, for the step's entrance: none for the
 * first step of a visit. `markBack` is called with the change that goes back.
 */
export function useStepDirection(step: string, isShowing: boolean) {
  const [isGoingBack, setIsGoingBack] = useState(false)
  const [shown, setShown] = useState<{
    step?: string
    direction?: "forward" | "back"
  }>({})
  if (isShowing && shown.step !== step) {
    setShown({
      step,
      direction:
        shown.step === undefined ? undefined : isGoingBack ? "back" : "forward",
    })
    if (isGoingBack) setIsGoingBack(false)
  }
  return { direction: shown.direction, markBack: () => setIsGoingBack(true) }
}

/**
 * The page every first-request journey is drawn on, in place of the app: the
 * mark, a way back where there is one, the step in a centred column, and the
 * dots as the only progress.
 *
 * When the first request lands, the page turns into "It worked" the way the
 * dashboard's first-run sheet does: a still copy of the send step is carried
 * off by the sheet's distortion wave, rising from the listening line
 * (`LANDING_SOURCE`), over the new step (`useLandingTransition`, which keeps
 * the sheet's guards: skipped under reduced motion, a deadline when the wave
 * is slow to get ready or the GPU refuses it, and input given to the new step
 * once the front has crossed it). For that one commit the frame keeps showing
 * the step before, which is the moment it is copied. What follows, from the
 * hold on the win to the next steps, is `landingPhase.ts`.
 */
export function PageFrame({
  step,
  direction,
  isShowing,
  isTall,
  onBack,
  dots,
  error,
  children,
}: {
  step: string
  direction: "forward" | "back" | undefined
  isShowing: boolean
  /** A screen that carries the most, so it starts higher on a phone. */
  isTall: boolean
  onBack: (() => void) | undefined
  dots: { count: number; current: number }
  error?: unknown
  children: ReactNode
}) {
  const faceRef = useRef<HTMLDivElement>(null)
  const isLanding = isShowing && step === "landed"
  const showsLanded = useLandingTransition(faceRef, isLanding)
  const prefersReducedMotion = usePrefersReducedMotion()
  // The step before, held for the commit in which it is copied.
  const last = useRef({ step, children })
  const isHolding = isLanding && !showsLanded
  if (!isHolding) last.current = { step, children }
  // Latched: a landing this frame saw happen, which the wave carries.
  const [sawLanding, setSawLanding] = useState(false)
  if (isHolding && !sawLanding) setSawLanding(true)
  const landing = useLandingPhase(
    faceRef,
    showsLanded,
    sawLanding && !prefersReducedMotion,
  )
  const shown = last.current
  // The wave is the landing's entrance, so the step does not slide in too.
  const entrance =
    shown.step === "landed" && !prefersReducedMotion ? undefined : direction

  return (
    // The wave's frame: the copy is laid over it, the page underneath.
    <div className="bg-background relative min-h-dvh">
      <div
        ref={faceRef}
        className="first-run bg-background text-foreground relative flex min-h-dvh flex-col items-center px-4 pt-6 pb-8 md:pt-11 md:pb-10"
      >
        {isShowing && onBack ? <BackControl onPress={onBack} /> : null}
        <ProductMark className="text-accent h-5 w-[1.375rem] shrink-0" />
        <main
          className={`flex w-full flex-1 flex-col items-center ${
            // A short window gives the steps the room above them, so a send
            // step fits without scrolling. "It worked" keeps the full room,
            // which its raised head (`.first-run-landed`) is set against.
            shown.step === "landed"
              ? "md:pt-[8.75rem]"
              : "md:pt-[clamp(2rem,100dvh_-_46rem,8.75rem)]"
          } ${isTall ? "pt-10" : "pt-[5.5rem]"}`}
        >
          <ErrorBanner error={error} />
          <div
            key={shown.step}
            className="first-run-step flex w-full flex-col items-center"
            data-direction={entrance}
          >
            <LandingPhaseContext.Provider value={landing}>
              {isShowing ? shown.children : null}
            </LandingPhaseContext.Provider>
          </div>
        </main>
        {isShowing && dots.count > 0 ? (
          <div className="pt-8">
            <StepDots
              count={dots.count}
              current={dots.current}
              isComplete={shown.step === "landed"}
            />
          </div>
        ) : null}
      </div>
    </div>
  )
}

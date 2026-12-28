import { useState } from "react"
import { wasFirstRunShownThisLoad } from "@/features/firstRun/shownThisLoad"
import { useOwnRequestCount } from "@/features/starPrompt/ownRequests"
import {
  useIdle,
  useMediaQuery,
  useNavFits,
  useShellBandUp,
  useUpdateQuestionOpen,
} from "@/features/starPrompt/shellWaits"
import {
  type Retirement,
  readStoredStarPrompt,
  writeRetirement,
} from "@/features/starPrompt/storage"
import { useGatewayUnreachable } from "@/shared/api/deployment"

/** The panel's height in the rail, measured on each pointer. */
const PANEL_HEIGHT_FINE_PX = 153
const PANEL_HEIGHT_COARSE_PX = 165
const COARSE_POINTER_QUERY = "(pointer: coarse)"
/** A phone held sideways has no room for a panel over the page. */
const SHORT_VIEWPORT_QUERY = "(max-height: 499px)"

/** The person's own requests before the prompt is offered. */
const REQUESTS_REQUIRED = 5

export type StarPromptMode = "docked" | "floating"

export interface StarPromptOptions {
  mode: StarPromptMode
  /** Whether the rail is collapsed, which has no room for the panel. */
  isCollapsed?: boolean
  /** Whether the phone is on Activity, the only route it floats over. */
  isActivityRoute?: boolean
}

export interface StarPromptState {
  /** Whether the panel may be on screen, with every wait resolved. */
  isEligible: boolean
  /** Retires the prompt in this browser. */
  retire: (value: Retirement) => void
}

/**
 * The star prompt's rules: five of the person's own requests, then five seconds
 * of quiet, and every condition that makes it wait.
 *
 * Nothing here retires the prompt. A wait only keeps it off screen, so the next
 * load that clears every condition offers it again.
 */
export function useStarPrompt({
  mode,
  isCollapsed = false,
  isActivityRoute = true,
}: StarPromptOptions): StarPromptState {
  // Read once: storage that refuses the read means no prompt at all, since a
  // dismissal could not be remembered.
  const [stored] = useState(readStoredStarPrompt)
  const [retired] = useState<Retirement | null>(stored?.retired ?? null)
  // Taken at mount: the first run replaces the shell, and this load saw it.
  const [isFirstVisit] = useState(wasFirstRunShownThisLoad)

  // A browser that can never show the prompt does not ask for the count.
  const ownRequests = useOwnRequestCount(
    stored !== null && retired === null && !isFirstVisit,
    REQUESTS_REQUIRED,
  )
  const gatewayDown = useGatewayUnreachable()
  const bandUp = useShellBandUp()
  const questionOpen = useUpdateQuestionOpen()
  const isCoarsePointer = useMediaQuery(COARSE_POINTER_QUERY)
  const isShortViewport = useMediaQuery(SHORT_VIEWPORT_QUERY)

  // Everything the panel waits for except the rail's own room and the quiet
  // period. The fit is read once these hold, so it is measured against a rail
  // that has settled.
  const isReady =
    stored !== null &&
    retired === null &&
    !isFirstVisit &&
    ownRequests !== undefined &&
    ownRequests >= REQUESTS_REQUIRED &&
    !gatewayDown &&
    !bandUp &&
    !questionOpen &&
    !isCollapsed &&
    (mode === "docked" || (isActivityRoute && !isShortViewport))

  const navFits = useNavFits(
    mode === "docked" && isReady,
    isCoarsePointer ? PANEL_HEIGHT_COARSE_PX : PANEL_HEIGHT_FINE_PX,
  )
  const hasRoom = mode === "docked" ? navFits === true : true
  // The quiet period starts once there is room, so a rail that frees up later
  // never shows the panel straight after a key press.
  const isIdle = useIdle(isReady && hasRoom)

  const isEligible = isReady && hasRoom && isIdle

  return {
    isEligible,
    // Storage only: the panel removes itself when its exit ends, so retiring
    // here must not pull it off screen mid-animation.
    retire: writeRetirement,
  }
}

import {
  QueryClient,
  QueryClientProvider,
  useQueryClient,
} from "@tanstack/react-query"
import { type AnyRoute, useRouter } from "@tanstack/react-router"
import {
  Component,
  type ComponentType,
  createContext,
  type ReactNode,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react"
import { PAGE_READS } from "@/app/nav/pageReads"
import type { NavPath } from "@/app/nav/types"
import { speculate } from "@/app/speculation"
import { markWarmed } from "@/shared/api/warmed"

// Below this a pointer is on its way across the rail, not at a row.
const INTENT_DELAY_MS = 50
// Long enough for reads that follow from other reads, short enough that a page
// nobody opened does not go on polling.
const HOLD_MS = 5_000

const never = () => false

interface WarmRow {
  onPointerEnter: () => void
  onPointerLeave: () => void
  onPointerDown: () => void
  onFocus: () => void
  onBlur: () => void
}

const Context = createContext<
  ((to: NavPath | null, delay: number) => void) | null
>(null)

/** Handlers for a rail row, so pointing at it reads what its page opens on. */
export function useWarmRow(to: NavPath, isActive = false): Partial<WarmRow> {
  const warm = useContext(Context)
  if (!warm || isActive || !PAGE_READS[to]) return {}
  const start = () => warm(to, INTENT_DELAY_MS)
  const stop = () => warm(null, 0)
  return {
    onPointerEnter: start,
    onPointerLeave: stop,
    // A touch has no hover before it, so the press is the first there is.
    onPointerDown: () => warm(to, 0),
    onFocus: start,
    onBlur: stop,
  }
}

/** Drops a failure: the page that hits it on opening is the one to say so. */
class Silently extends Component<{ children: ReactNode }> {
  state = { hasFailed: false }

  static getDerivedStateFromError() {
    return { hasFailed: true }
  }

  render() {
    return this.state.hasFailed ? null : this.props.children
  }
}

/** Reads the page a row leads to while the pointer rests on the row. */
export function PageWarmer({ children }: { children: ReactNode }) {
  const [reading, setReading] = useState<{
    path: NavPath
    Reads: ComponentType
  } | null>(null)
  const intent = useRef<ReturnType<typeof setTimeout>>(undefined)
  const release = useRef<ReturnType<typeof setTimeout>>(undefined)
  const pressed = useRef<NavPath | null>(null)
  const latest = useRef<NavPath | null>(null)

  const warm = useMemo(
    () => (to: NavPath | null, delay: number) => {
      // A press focuses the link too, which must not put its read off.
      if (to !== null && pressed.current === to) return
      pressed.current = delay === 0 ? to : null
      clearTimeout(intent.current)
      const load = to && PAGE_READS[to]
      if (!load) return
      intent.current = setTimeout(() => {
        pressed.current = null
        latest.current = to
        void speculate(async () => {
          const reads = await load()
          if (latest.current !== to) return
          setReading({ path: to, Reads: reads.default })
          clearTimeout(release.current)
          release.current = setTimeout(() => setReading(null), HOLD_MS)
        })
      }, delay)
    },
    [],
  )
  useEffect(
    () => () => {
      clearTimeout(intent.current)
      clearTimeout(release.current)
      latest.current = null
    },
    [],
  )

  // Shares the app's cache, but reads only what is missing from it.
  const app = useQueryClient()
  const [filler] = useState(
    () =>
      new QueryClient({
        queryCache: app.getQueryCache(),
        mutationCache: app.getMutationCache(),
        defaultOptions: {
          ...app.getDefaultOptions(),
          queries: {
            ...app.getDefaultOptions().queries,
            refetchOnMount: never,
          },
        },
      }),
  )
  useEffect(
    () =>
      app.getQueryCache().subscribe((event) => {
        if (
          event.type === "observerAdded" &&
          event.observer.options.refetchOnMount === never &&
          event.query.state.data === undefined
        ) {
          markWarmed(event.query)
        }
      }),
    [app],
  )

  return (
    <Context.Provider value={warm}>
      {children}
      {reading ? (
        <QueryClientProvider client={filler}>
          <Silently key={reading.path}>
            <reading.Reads />
          </Silently>
        </QueryClientProvider>
      ) : null}
    </Context.Provider>
  )
}

function whenIdle(run: () => void): () => void {
  // Safari has no requestIdleCallback.
  if (typeof window.requestIdleCallback !== "function") {
    const timer = setTimeout(run, 200)
    return () => clearTimeout(timer)
  }
  const handle = window.requestIdleCallback(run, { timeout: 2_000 })
  return () => window.cancelIdleCallback(handle)
}

function savesData(): boolean {
  const { connection } = navigator as Navigator & {
    connection?: { saveData?: boolean; effectiveType?: string }
  }
  return (
    connection?.saveData === true || /2g/.test(connection?.effectiveType ?? "")
  )
}

/**
 * Loads the chunks of the pages the rail offers, one at a time and only while
 * the browser is idle, so a press never waits for code.
 */
export function useWarmChunks(paths: readonly NavPath[]) {
  const router = useRouter()
  const key = paths.join(" ")
  useEffect(() => {
    if (key === "" || savesData()) return
    let cancel: (() => void) | undefined
    let isStopped = false
    const queue = key.split(" ") as NavPath[]
    const next = () => {
      const to = queue.shift()
      if (to === undefined || isStopped) return
      cancel = whenIdle(() => {
        void speculate(() => loadPage(router, to)).then(next)
      })
    }
    next()
    return () => {
      isStopped = true
      cancel?.()
    }
  }, [router, key])
}

function loadPage(
  router: ReturnType<typeof useRouter>,
  to: NavPath,
): Promise<unknown> {
  const loads: unknown[] = [PAGE_READS[to]?.()]
  let route: AnyRoute | undefined = router.routesByPath[
    to as keyof typeof router.routesByPath
  ] as AnyRoute | undefined
  while (route) {
    loads.push(router.loadRouteChunk(route))
    route = route.parentRoute
  }
  // All of them, so none can fail after the speculation is over.
  return Promise.allSettled(loads)
}

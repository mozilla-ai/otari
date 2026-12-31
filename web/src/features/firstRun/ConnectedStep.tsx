import type { HostedModel } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { StepHead } from "./StepHead"

const MAX_LANES = 7
const MAX_CHIPS = 4

interface Lane {
  vendor: string
  models: string[]
  count: number
}

/** A model as its vendor's lane names it: the id without the vendor in front. */
export function modelLabel(model: string): string {
  const slash = model.indexOf("/")
  return slash === -1 ? model : model.slice(slash + 1)
}

/** The models the gateway serves, by the vendor that makes them, the largest first. */
export function lanesOf(models: readonly HostedModel[]): Lane[] {
  const byVendor = new Map<string, string[]>()
  for (const model of models) {
    if (!model.enabled) continue
    const vendor = model.vendor ?? "Other"
    byVendor.set(vendor, [...(byVendor.get(vendor) ?? []), model.model])
  }
  return [...byVendor.entries()]
    .map(([vendor, names]) => ({
      vendor,
      models: names.sort(),
      count: names.length,
    }))
    .sort((a, b) => b.count - a.count || a.vendor.localeCompare(b.vendor))
}

/**
 * What connecting brought: the models by vendor, counted from the list the
 * gateway received rather than from anything promised beforehand.
 */
export function ConnectedStep({
  models,
  isLoading,
  error,
  onRetry,
  onContinue,
}: {
  /** otari.ai's models as the gateway stored them; undefined while they load. */
  models: readonly HostedModel[] | undefined
  isLoading: boolean
  /** Why there is no list, where reading it failed. */
  error: unknown
  onRetry: () => void
  onContinue: () => void
}) {
  const lanes = models ? lanesOf(models) : []
  const total = lanes.reduce((sum, lane) => sum + lane.count, 0)
  const shown = lanes.slice(0, MAX_LANES)
  const hidden = lanes.length - shown.length
  const isUnread = !models && Boolean(error)

  return (
    <>
      <StepHead title="otari.ai is connected" />
      <div className="flex w-full flex-col items-center gap-6 pt-8">
        <section
          aria-label="Models on this gateway"
          className="border-border-strong bg-surface flex w-full flex-col border px-4 pt-3 pb-4 md:w-[40rem] md:px-6"
        >
          {shown.length > 0 ? (
            <ul className="flex flex-col">
              {shown.map((lane) => (
                <li
                  key={lane.vendor}
                  className="flex items-center gap-3 py-1.5"
                >
                  <span className="text-caption w-24 shrink-0">
                    {lane.vendor}
                  </span>
                  <span className="flex min-w-0 flex-1 gap-1.5 overflow-hidden">
                    {lane.models.slice(0, MAX_CHIPS).map((name) => (
                      <span
                        key={name}
                        className="text-mono-micro border-border-strong bg-surface text-foreground shrink-0 border px-[7px] py-px"
                      >
                        {modelLabel(name)}
                      </span>
                    ))}
                  </span>
                  <span className="text-mono-micro text-subtle w-6 shrink-0 text-right tabular-nums">
                    {lane.count}
                  </span>
                </li>
              ))}
              {hidden > 0 ? (
                <li className="text-caption text-subtle py-1.5">
                  +{hidden} more {hidden === 1 ? "provider" : "providers"}
                </li>
              ) : null}
            </ul>
          ) : isUnread ? (
            <div className="flex flex-col items-start gap-2 py-2">
              <ErrorBanner error={error} />
              <Button variant="ghost" onPress={onRetry}>
                Try again
              </Button>
            </div>
          ) : (
            <p className="text-caption text-subtle py-2" role="status">
              {isLoading ? "Reading the model list…" : "No models yet."}
            </p>
          )}
          {isUnread ? null : (
            <div className="border-border mt-2 flex items-baseline justify-between border-t pt-4">
              <span className="text-mono-overline text-subtle">
                Ready on this gateway
              </span>
              <span className="text-mono-caption text-subtle tabular-nums">
                <span className="text-display text-accent">{total}</span>{" "}
                {total === 1 ? "model" : "models"}
              </span>
            </div>
          )}
        </section>
        <Button
          variant="primary"
          size="lg"
          onPress={onContinue}
          className="w-full md:w-80"
        >
          Send your first request
        </Button>
      </div>
    </>
  )
}

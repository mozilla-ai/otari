import type { SessionModel } from "@/client"
import { MakerMark } from "@/shared/components/marks/BrandMark"
import { hasMakerMark } from "@/shared/helpers/brandMarkKeys"

/** At most this many makers lead a row; the count still covers every model. */
const MAX_MAKERS = 3

/** One mark per maker, in the order of their models, the main model's maker first. */
export function sessionMakers(
  models: readonly SessionModel[],
): { key: string; label: string; maker: string }[] {
  const seen = new Set<string>()
  const makers: { key: string; label: string; maker: string }[] = []
  for (const model of models) {
    // A model nobody can say who made stands alone, under its own name.
    const key = model.maker ?? `model:${model.model}`
    if (seen.has(key)) continue
    seen.add(key)
    makers.push({
      key,
      label: model.maker ?? model.name,
      maker: model.maker ?? "",
    })
    if (makers.length === MAX_MAKERS) break
  }
  return makers
}

/** How the cell reads out: the main model, then every other one by name. */
export function modelsReadout(models: readonly SessionModel[]): string {
  const [main, ...others] = models
  if (!main) return ""
  if (others.length === 0) return main.name
  const noun = others.length === 1 ? "model" : "models"
  return `${main.name}, and ${others.length} other ${noun}: ${others
    .map((model) => model.name)
    .join(", ")}`
}

/**
 * One maker's mark, bare like the provider icon, on a knockout of the row's own
 * ground a little larger than the mark, so where marks overlap the one on top
 * cuts a gap into the one beneath instead of the two merging. `--row-ground`
 * follows the row through rest, hover and peeked. `isolate` paints each
 * knockout whole: without it every ground paints before any mark, and the mark
 * beneath shows through.
 */
function MakerTile({ label, maker }: { label: string; maker: string }) {
  return (
    <span className="isolate flex size-[1.125rem] shrink-0 items-center justify-center bg-[var(--row-ground,var(--color-background))] text-foreground not-last:-ml-1">
      {maker && hasMakerMark(maker) ? (
        <MakerMark vendorSlug={maker} label={label} step={14} />
      ) : (
        <span className="text-shell-monogram font-mono font-medium uppercase">
          {label.trim().slice(0, 1)}
        </span>
      )}
    </span>
  )
}

/**
 * The models a session used: each maker's mark, the main model first and on
 * top, then the main model's name and a count of the others. The marks are
 * decorative; the cell reads out every model by name, and hovering it lists
 * them.
 */
export function SessionModels({ models }: { models: readonly SessionModel[] }) {
  const [main] = models
  if (!main) return <span className="text-subtle">—</span>
  const makers = sessionMakers(models)
  return (
    <span
      className="flex max-w-64 min-w-0 items-center gap-2"
      title={models.map((model) => model.name).join("\n")}
    >
      {/* Reversed in the DOM and laid out right to left, so the first maker
          sits leftmost and, painted last, on top. */}
      <span aria-hidden className="flex shrink-0 flex-row-reverse">
        {[...makers].reverse().map((maker) => (
          <MakerTile key={maker.key} label={maker.label} maker={maker.maker} />
        ))}
      </span>
      <span aria-hidden className="truncate text-body">
        {main.name}
      </span>
      {models.length > 1 ? (
        <span
          aria-hidden
          className="shrink-0 text-mono-caption whitespace-nowrap text-subtle"
        >
          +{models.length - 1}
        </span>
      ) : null}
      <span className="sr-only">{modelsReadout(models)}</span>
    </span>
  )
}

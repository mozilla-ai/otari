import type { SessionModel } from "@/client"
import { MiddleTruncate } from "@/design-system/content/MiddleTruncate"
import { Tooltip } from "@/design-system/overlays/Tooltip"
import { MakerMark } from "@/shared/components/marks/BrandMark"
import { hasMakerMark } from "@/shared/helpers/brandMarkKeys"

/** At most this many makers lead a row; the count still covers every model. */
const MAX_MAKERS = 3

/** One mark per maker, in the order of their models, the main model's maker first. */
export function sessionMakers(
  models: readonly SessionModel[],
): { key: string; label: string; maker: string | null }[] {
  const seen = new Set<string>()
  const makers: { key: string; label: string; maker: string | null }[] = []
  for (const model of models) {
    // A model nobody can say who made stands alone, under its own name.
    const key = model.maker ?? `model:${model.model}`
    if (seen.has(key)) continue
    seen.add(key)
    makers.push({
      key,
      label: model.maker ?? model.name,
      maker: model.maker,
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
 * A maker's mark on a knockout of the row's ground, so an overlapping mark cuts
 * a gap into the one beneath instead of merging with it. `isolate` paints each
 * knockout whole; without it every ground paints before any mark.
 */
function MakerTile({ label, maker }: { label: string; maker: string | null }) {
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

/** Every model a session used, one line each with its maker's mark. */
function ModelList({ models }: { models: readonly SessionModel[] }) {
  return (
    <ul className="flex flex-col gap-1.5 py-0.5 [--row-ground:transparent]">
      {models.map((model) => (
        <li key={model.model} className="flex items-center gap-2">
          <MakerTile label={model.maker ?? model.name} maker={model.maker} />
          <span>{model.name}</span>
        </li>
      ))}
    </ul>
  )
}

/**
 * The models a session used: each maker's mark, the main model first and on
 * top, then the main model's name and a count of the others. Hovering or
 * focusing the cell lists every model; the cell also reads them all out.
 */
export function SessionModels({ models }: { models: readonly SessionModel[] }) {
  const [main] = models
  if (!main) return <span className="text-subtle">—</span>
  const makers = sessionMakers(models)
  return (
    <Tooltip content={<ModelList models={models} />} delay={0}>
      <span className="group/models flex max-w-64 min-w-0 items-center gap-2">
        {/* Reversed in the DOM and laid out right to left, so the first maker
            sits leftmost and, painted last, on top. */}
        <span aria-hidden className="flex shrink-0 flex-row-reverse">
          {[...makers].reverse().map((maker) => (
            <MakerTile
              key={maker.key}
              label={maker.label}
              maker={maker.maker}
            />
          ))}
        </span>
        <span aria-hidden className="flex min-w-0">
          {/* The tooltip lists every spelling, so no title of its own. */}
          <MiddleTruncate
            text={main.name}
            title={null}
            className="text-body decoration-foreground/60 decoration-dotted underline-offset-4 group-hover/models:underline"
          />
        </span>
        {models.length > 1 ? (
          <span
            aria-hidden
            className="shrink-0 text-mono-caption whitespace-nowrap text-subtle group-hover/models:text-foreground"
          >
            +{models.length - 1}
          </span>
        ) : null}
        <span className="sr-only">{modelsReadout(models)}</span>
      </span>
    </Tooltip>
  )
}

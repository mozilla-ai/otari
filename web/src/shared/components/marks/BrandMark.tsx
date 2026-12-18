import { lazy, Suspense } from "react"

import { ProductMark } from "@/design-system/ProductMark"
import type { MarkKind } from "@/shared/components/marks/BrandMarkGlyph"
import {
  hasHarnessMark,
  hasLanguageMark,
  hasMakerMark,
  hasProviderMark,
  isProductMarkHarness,
  isProductMarkProvider,
  languageLabel,
} from "@/shared/helpers/brandMarkKeys"
import { providerDisplayName } from "@/shared/helpers/providers"

/**
 * The geometry, fetched after paint.
 *
 * The path data for every mark is about 130 kB, against ~3 kB for the list of which
 * companies have one. Statically imported, every visitor to a page with a mark
 * on it downloaded all of the art before the page painted, for the handful of
 * providers a deployment actually has. So the question "is there a mark" stays
 * synchronous, from `brandMarkKeys`, and only the drawing is deferred.
 *
 * The fallback is the reserved box at the mark's own size rather than `null`,
 * because these sit above the fold: an empty box that becomes a mark does not
 * move the row, where a box appearing from nothing would.
 */
const BrandMarkGlyph = lazy(
  () => import("@/shared/components/marks/BrandMarkGlyph"),
)

/**
 * The two steps a mark is drawn at.
 *
 * 16 sits beside the 14px body roles, 14 beside the 13px mono rows and the
 * caption lines. Both are declared here rather than taken as a number, so a
 * third size is a decision somebody makes in the design rather than a call site
 * inventing one.
 */
export type BrandMarkStep = 16 | 14

const BOX: Record<BrandMarkStep, string> = {
  16: "size-4",
  14: "size-3.5",
}

/** The mark's footprint, held while the geometry is in flight. */
function Reserved({ box }: { box: string }) {
  return <span aria-hidden="true" className={`${box} shrink-0`} />
}

function Glyph({
  markKey,
  kind,
  box,
}: {
  markKey: string
  kind: MarkKind
  box: string
}) {
  return (
    <Suspense fallback={<Reserved box={box} />}>
      <BrandMarkGlyph markKey={markKey} kind={kind} box={box} />
    </Suspense>
  )
}

/**
 * The stand-in for a company with no mark: its initial in a bordered box.
 *
 * A tile rather than a blank, because a missing mark is the ordinary case and
 * not a fault. An operator names their own instances, and some ids have no mark
 * anyone would recognize.
 *
 * Stays in this module rather than the deferred one: a deployment with no
 * marked providers should not fetch 130 kB of geometry to draw a letter.
 */
function Lettermark({ label, box }: { label: string; box: string }) {
  return (
    <span
      aria-hidden="true"
      // `bg-surface-alt` is the registered utility for `--color-surface-muted`;
      // `bg-surface-muted` compiles to nothing (see `Login`'s CODE_CHIP).
      // `text-shell-monogram` carries the 9px step and nothing else, so the
      // family and the weight are set here, as `Avatar` sets its own. That role
      // is borrowed rather than declared again at a third name: its docblock's
      // reasoning is this tile's exactly, one glyph in a small box being
      // recognized rather than read. If the "shell" in it reads wrong here,
      // renaming the role is the fix.
      //
      // Close to `design-system/indicators/Avatar`, deliberately not it: that
      // one is 20px or 26px with a sans semibold monogram, where these are 16px
      // and 14px in mono, and reaching for it would mean overriding a
      // primitive's own size from a call site.
      className={`${box} text-shell-monogram flex shrink-0 items-center justify-center border border-control-border bg-surface-alt font-mono font-medium uppercase`}
    >
      {label.trim().slice(0, 1)}
    </span>
  )
}

/**
 * A provider's own mark, or a lettermark tile when it has none.
 *
 * Always drawn beside the provider's name, never instead of it, which is what
 * lets sibling ids share a mark: `azureopenai` and `azureanthropic` are both
 * Azure credentials and carry the Azure mark, and the name is what tells them
 * apart.
 *
 * Monochrome and inheriting the page's text ink. See `brandMarks` for why a
 * per-vendor brand color is not an option.
 *
 * Whether a surface shows tiles at all is the caller's call, not this
 * component's, and the rule is per list: if no row on a surface resolves a
 * mark, no row gets a slot; if any row does, every row carries one and the
 * unresolved rows tile.
 */
export function ProviderMark({
  providerId,
  step = 16,
  label,
}: {
  /** The provider id or instance name the mark is keyed on. */
  providerId: string
  step?: BrandMarkStep
  /**
   * The label shown beside the mark, whose first character the tile takes. The
   * displayed label rather than the id, so a renamed instance tiles as the
   * operator spelled it.
   */
  label?: string
}) {
  const box = BOX[step]

  // Our own models take the product mark. It is not square (273x250), and the
  // default `preserveAspectRatio` fits it inside the box rather than stretching
  // it, so it shares the step without sharing the aspect.
  if (isProductMarkProvider(providerId)) {
    return <ProductMark className={`${box} shrink-0`} />
  }
  if (!hasProviderMark(providerId)) {
    return (
      <Lettermark label={label ?? providerDisplayName(providerId)} box={box} />
    )
  }
  return <Glyph markKey={providerId} kind="provider" box={box} />
}

/**
 * A model maker's mark, or a lettermark tile when it has none.
 *
 * Keyed on the vendor slug rather than the vendor's display string, because the
 * catalog id already carries that slug and recomputing it here would mirror the
 * gateway's normalization in a second place. `makerKeyOf` in the catalog module
 * is what reads it off a row.
 */
export function MakerMark({
  vendorSlug,
  label,
  step = 14,
}: {
  /** The vendor slug from the catalog id, e.g. `mistralai` or `z-ai`. */
  vendorSlug: string
  /** The maker as it reads on the row, whose first character the tile takes. */
  label: string
  step?: BrandMarkStep
}) {
  const box = BOX[step]
  return hasMakerMark(vendorSlug) ? (
    <Glyph markKey={vendorSlug} kind="maker" box={box} />
  ) : (
    <Lettermark label={label} box={box} />
  )
}

/**
 * Whether any of these providers has a mark, which is what decides if a list
 * reserves the slot at all.
 *
 * A list where nothing resolves would otherwise be a column of identical
 * tiles, which carries no information and costs every row 16px of indent.
 */
export function anyProviderMark(providerIds: readonly string[]): boolean {
  return providerIds.some(hasProviderMark)
}

/** The same question for a list of makers. */
export function anyMakerMark(vendorSlugs: readonly string[]): boolean {
  return vendorSlugs.some(hasMakerMark)
}

/**
 * The mark of the client that sent a session: an agent harness's own mark, else
 * the language the client was written in, else a lettermark tile of its name.
 *
 * Otari SDKs take the product mark. A session with neither a harness nor a
 * known language keeps an empty slot.
 */
export function HarnessMark({
  harness,
  language,
  step = 16,
}: {
  harness: string | null
  /** The session's `client_language`, drawn when the harness has no mark. */
  language?: string | null
  step?: BrandMarkStep
}) {
  const box = BOX[step]
  if (harness && isProductMarkHarness(harness)) {
    return <ProductMark className={`${box} shrink-0`} />
  }
  if (harness && hasHarnessMark(harness)) {
    return <Glyph markKey={harness} kind="harness" box={box} />
  }
  if (language && hasLanguageMark(language)) {
    // Unlike an agent's mark, the language is not in the name beside it, so it is
    // read out. The text is out of flow, so the slot keeps the mark's width.
    return (
      <>
        <Glyph markKey={language} kind="language" box={box} />
        <span className="sr-only">{`Client language: ${languageLabel(language)}`}</span>
      </>
    )
  }
  return harness ? (
    <Lettermark label={harness} box={box} />
  ) : (
    <Reserved box={box} />
  )
}

/** Whether any of these sessions' clients has a mark, which decides if a list reserves the slot. */
export function anyHarnessMark(
  sessions: readonly {
    harness: string | null
    client_language?: string | null
  }[],
): boolean {
  return sessions.some(
    ({ harness, client_language }) =>
      (harness !== null && hasHarnessMark(harness)) ||
      (client_language != null && hasLanguageMark(client_language)),
  )
}

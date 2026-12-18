import { Input, Label, TextField } from "@heroui/react"
import { useState } from "react"
import type { RatesDocument } from "@/client"
import { FormDialog } from "@/design-system/feedback/FormDialog"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { RadioGroup } from "@/design-system/forms/RadioGroup"
import { useDirtySnapshot } from "@/design-system/forms/useDirtySnapshot"
import { allowsFieldAutoFocus } from "@/design-system/helpers/autoFocus"
import { ModelComboBox } from "@/features/models/ModelComboBox"
import { isValidModelKey } from "@/features/models/modelKey"
import {
  hasOutputRate,
  PRICING_UNIT_DESCRIPTION,
  PRICING_UNIT_OPTIONS,
  type PricingUnit,
  pricingUnitOf,
  ratesForUnit,
  toStoredRate,
  unitOutputRateLabel,
  unitRateLabel,
} from "@/features/models/pricingUnit"

// Per-1M rates an operator enters to price a model. Input and output are
// required; the cache rates are optional (blank folds those tokens into the
// fresh-input charge, matching how unset cache pricing behaves).
// `unit` is set only by a dialog that offers the choice, and a rate in any
// other unit arrives already converted to its per-million value. `rates` is set
// for a price the per-million fields would store in the wrong place (a second
// of video), and is then sent instead of them.
export interface ManualRates {
  input_price_per_million: number
  output_price_per_million: number
  cache_read_price_per_million?: number
  cache_write_price_per_million?: number
  unit?: PricingUnit
  rates?: RatesDocument
}

interface RateFieldProps {
  label: string
  value: string
  onChange: (value: string) => void
  isRequired?: boolean
  autoFocus?: boolean
}

function RateField({
  label,
  value,
  onChange,
  isRequired,
  autoFocus,
}: RateFieldProps) {
  return (
    <TextField
      value={value}
      onChange={onChange}
      isRequired={isRequired}
      className="flex flex-col gap-1"
    >
      <Label className="text-body">{label}</Label>
      <Input
        inputMode="decimal"
        placeholder="0.00"
        // A raw Input, so the touch-screen rule the field primitives apply
        // is applied here.
        autoFocus={autoFocus && allowsFieldAutoFocus()}
      />
    </TextField>
  )
}

function parseRate(value: string): number | null {
  const trimmed = value.trim()
  if (trimmed === "") return null
  const parsed = Number(trimmed)
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : Number.NaN
}

export interface SetPriceDialogProps {
  isOpen: boolean
  onOpenChange: (open: boolean) => void
  /**
   * Saves the rates. Awaited, and a rejection is reported inside this dialog:
   * the pending and error state live here, below the caller's key, so a refused
   * save cannot greet the next open (feedback.md). The callers each own a
   * different endpoint, which is why the mutation itself stays with them.
   */
  onSubmit: (rates: ManualRates, modelKey: string) => Promise<unknown>
  /** Dialog heading; defaults to "Set price". */
  title?: string
  /**
   * The submit's label, which is also its trigger's, word for word
   * (actions.md). Defaults to "Set price".
   */
  submitLabel?: string
  /** Body copy explaining what the rates apply to. */
  description?: string
  /**
   * Also collect the model key the rates apply to, for pricing a model that is
   * not in the catalog (a provider without model discovery). The trimmed key
   * is passed to `onSubmit`; without this the second argument is an empty string.
   */
  collectModelKey?: boolean
  /**
   * Seeds the model key each time the dialog opens (a selector taken from a
   * search box, a logged request, or a provider prefix). Only read with
   * `collectModelKey`.
   */
  initialModelKey?: string
  /** Offer the unit the price is per (tokens, requests, images, seconds, and so on). */
  chooseUnit?: boolean
  /** The unit selected when the dialog opens. Only read with `chooseUnit`. */
  initialUnit?: PricingUnit
}

export function SetPriceDialog({
  isOpen,
  onOpenChange,
  onSubmit,
  submitLabel = "Set price",
  title = "Set price",
  description,
  collectModelKey = false,
  initialModelKey = "",
  chooseUnit = false,
  initialUnit = "token",
}: SetPriceDialogProps) {
  // Seeded on mount only, because the caller remounts this on each open.
  // Reopening for a different selection must not inherit the last rates, which
  // is a real footgun when the values set money.
  const [modelKey, setModelKey] = useState(initialModelKey)
  const [unit, setUnit] = useState<PricingUnit>(
    chooseUnit ? initialUnit : "token",
  )
  // Switching the unit swaps the rate fields, and a remounted field must not
  // pull focus out of the radio group the operator is still in.
  const [unitChanged, setUnitChanged] = useState(false)
  const focusFirstRate = !collectModelKey && !unitChanged
  const [input, setInput] = useState("")
  const [output, setOutput] = useState("")
  const [cacheRead, setCacheRead] = useState("")
  const [cacheWrite, setCacheWrite] = useState("")
  // One predicate naming every field, so what "unsaved" means cannot drift
  // from what the form holds.
  const { isDirty } = useDirtySnapshot({
    modelKey,
    unit,
    input,
    output,
    cacheRead,
    cacheWrite,
  })

  const inputRate = parseRate(input)
  const outputRate = parseRate(output)
  const cacheReadRate = parseRate(cacheRead)
  const cacheWriteRate = parseRate(cacheWrite)

  const keyInvalid = collectModelKey && !isValidModelKey(modelKey)
  // A price in any unit but tokens is one rate: there is no output, and no
  // cache. A minute of audio has an output rate, left blank where nothing is made.
  const isTokens = unit === "token"

  const isInvalid =
    keyInvalid ||
    inputRate === null ||
    Number.isNaN(inputRate) ||
    (hasOutputRate(unit) && Number.isNaN(outputRate ?? 0)) ||
    (isTokens &&
      (outputRate === null ||
        Number.isNaN(outputRate) ||
        Number.isNaN(cacheReadRate ?? 0) ||
        Number.isNaN(cacheWriteRate ?? 0)))

  // Owned here rather than by the caller: below its key, so both reset with the
  // draft on the next open.
  const [isSaving, setIsSaving] = useState(false)
  const [failure, setFailure] = useState<unknown>(undefined)

  const rates = (): ManualRates | undefined => {
    if (isInvalid || inputRate === null) return undefined
    if (!isTokens) {
      const block = ratesForUnit(inputRate, unit)
      return {
        input_price_per_million: toStoredRate(inputRate, unit),
        output_price_per_million: hasOutputRate(unit)
          ? toStoredRate(outputRate ?? 0, unit)
          : 0,
        unit,
        ...(block === undefined ? {} : { rates: block }),
      }
    }
    if (outputRate === null) return undefined
    return {
      input_price_per_million: inputRate,
      output_price_per_million: outputRate,
      ...(cacheReadRate !== null && !Number.isNaN(cacheReadRate)
        ? { cache_read_price_per_million: cacheReadRate }
        : {}),
      ...(cacheWriteRate !== null && !Number.isNaN(cacheWriteRate)
        ? { cache_write_price_per_million: cacheWriteRate }
        : {}),
      ...(chooseUnit ? { unit } : {}),
    }
  }

  const submit = () => {
    const body = rates()
    if (body === undefined) return
    if (isSaving) return
    setFailure(undefined)
    setIsSaving(true)
    onSubmit(body, modelKey.trim())
      .catch((error: unknown) => setFailure(error))
      .finally(() => setIsSaving(false))
  }

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={onOpenChange}
      size="lg"
      title={title}
      description={description}
      submitLabel={submitLabel}
      onSubmit={submit}
      isPending={isSaving}
      isSubmitDisabled={isInvalid}
      isDirty={isDirty}
      error={failure}
    >
      {collectModelKey ? (
        // Suggestions rather than a whitelist: a provider that serves no model
        // listing is the whole reason this field exists, so what discovery has
        // not seen still has to be typeable. Both call sites are gated on
        // operating the deployment, which is what /v1/models/discoverable asks
        // for.
        <ModelComboBox
          label="Model key"
          value={modelKey}
          onChange={setModelKey}
          isRequired
          autoFocus
          isInvalid={modelKey.trim() !== "" && keyInvalid}
          errorMessage="Include the provider or instance prefix, as in ollama:llama3.2."
          description="The selector callers send as model, prefix included (for example vllm:mistral-small)."
        />
      ) : null}
      {chooseUnit ? (
        <RadioGroup
          label="Priced per"
          orientation="horizontal"
          value={unit}
          onChange={(value) => {
            setUnitChanged(true)
            setUnit(pricingUnitOf(value))
          }}
          options={PRICING_UNIT_OPTIONS}
          description={PRICING_UNIT_DESCRIPTION}
        />
      ) : null}
      {isTokens ? (
        <>
          <div className="grid gap-3 sm:grid-cols-2">
            <RateField
              label="Input $ / 1M"
              value={input}
              onChange={setInput}
              isRequired
              autoFocus={focusFirstRate}
            />
            <RateField
              label="Output $ / 1M"
              value={output}
              onChange={setOutput}
              isRequired
            />
            <RateField
              label="Cache read $ / 1M"
              value={cacheRead}
              onChange={setCacheRead}
            />
            <RateField
              label="Cache write $ / 1M"
              value={cacheWrite}
              onChange={setCacheWrite}
            />
          </div>
          <InfoBanner tone="info">
            Leave a cache rate blank to bill those tokens at the input rate.
          </InfoBanner>
        </>
      ) : (
        <div className="grid gap-3 sm:grid-cols-2">
          <RateField
            label={unitRateLabel(unit)}
            value={input}
            onChange={setInput}
            isRequired
            autoFocus={focusFirstRate}
          />
          {hasOutputRate(unit) ? (
            <RateField
              label={unitOutputRateLabel(unit)}
              value={output}
              onChange={setOutput}
            />
          ) : null}
        </div>
      )}
    </FormDialog>
  )
}

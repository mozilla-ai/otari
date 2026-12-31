import { Input, Label, TextField } from "@heroui/react"
import { useState } from "react"

import type { OrganizationPricingOverride, RatesDocument } from "@/client"
import { FormDialog } from "@/design-system/feedback/FormDialog"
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
  pricesAudio,
  pricingUnitOf,
  ratesForUnit,
  toEnteredRate,
  toStoredRate,
  unitOutputRateLabel,
  unitRateLabel,
} from "@/features/models/pricingUnit"
import { useModels } from "@/shared/api/models"
import { useDeploymentOperator } from "@/shared/api/organizations"
import {
  useCreateOrganizationPricing,
  useReplaceOrganizationPricing,
} from "@/shared/api/pricing"
import {
  deploymentManagedSelectors,
  findOverlapping,
  managedModelReason,
  parseRate,
  periodBlockedReason,
} from "./pricingOverride"

// The form behind both Add and Edit. One component rather than two, because the
// only difference is whether the model key is editable: the endpoint replaces a
// row wholesale, so an edit sends every field exactly as an add does, and a
// shared form is what keeps that true.

export interface PricingOverrideDraft {
  model_key: string
  input_price_per_million: number
  output_price_per_million: number
  cache_read_price_per_million: number | null
  cache_write_price_per_million: number | null
  effective_from: string | null
  effective_to: string | null
  unit: PricingUnit
  /** The edited row's context tiers, which the form does not show, kept since a replacement clears what it omits. */
  pricing_tiers?: OrganizationPricingOverride["pricing_tiers"]
  /** Set for a price the per-million fields would store in the wrong place, and sent instead of them. */
  rates?: RatesDocument
}

/** The body a draft is saved as: its block alone where it has one, since the endpoint refuses the two together. */
function overrideBody(draft: PricingOverrideDraft) {
  const { rates, ...columns } = draft
  if (rates === undefined) return columns
  const { model_key, effective_from, effective_to } = draft
  return { model_key, effective_from, effective_to, rates }
}

interface RateFieldProps {
  label: string
  value: string
  onChange: (value: string) => void
  isRequired?: boolean
  description?: string
  /** Takes focus on mount, for the instance that is the form's first field. */
  autoFocus?: boolean
}

function RateField({
  label,
  value,
  onChange,
  isRequired,
  description,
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
      {description ? <span className="text-caption">{description}</span> : null}
    </TextField>
  )
}

// A datetime-local value, which is what the two period inputs exchange. Rendered
// from an ISO instant in the browser's zone, and read back as one.
function toLocalInput(iso: string | null | undefined): string {
  if (!iso) return ""
  const parsed = new Date(iso)
  if (Number.isNaN(parsed.getTime())) return ""
  const offsetMs = parsed.getTimezoneOffset() * 60_000
  return new Date(parsed.getTime() - offsetMs).toISOString().slice(0, 16)
}

function fromLocalInput(value: string): string | null {
  const trimmed = value.trim()
  if (trimmed === "") return null
  const parsed = new Date(trimmed)
  return Number.isNaN(parsed.getTime()) ? null : parsed.toISOString()
}

function rateToInput(value: number | null | undefined): string {
  return value === null || value === undefined ? "" : String(value)
}

export interface PricingOverrideDialogProps {
  isOpen: boolean
  onOpenChange: (open: boolean) => void
  /** The row being edited; absent means this is an add. */
  editing?: OrganizationPricingOverride
  /** A selector to open an add on, as the catalog's "Set your rate…" action arrives with one. */
  initialModelKey?: string
  /** Every stored override, so an overlapping period is refused before the request. */
  existing: readonly OrganizationPricingOverride[]
  /** Called once a save has landed, so the caller can close this. */
  onSaved: () => void
}

export function PricingOverrideDialog({
  isOpen,
  onOpenChange,
  editing: opened,
  initialModelKey = "",
  existing,
  onSaved,
}: PricingOverrideDialogProps) {
  // Held, so a caller that picks another row meanwhile cannot turn this draft
  // into a save over that one.
  const [editing] = useState(opened)
  // Below the caller's key with the draft, so a refused save cannot greet the
  // next open (dialogs.md: the component that renders the FormDialog owns the
  // draft *and* its mutation).
  const create = useCreateOrganizationPricing()
  const replace = useReplaceOrganizationPricing()
  // The provider list is refused to an organization admin. Gated on `isOpen`:
  // the dialog also renders, closed, for members and viewers.
  const catalog = useModels(isOpen)
  const { isOperator } = useDeploymentOperator()
  const managed = deploymentManagedSelectors(catalog.data?.data)
  const save = (draft: PricingOverrideDraft) => {
    const onDone = { onSuccess: onSaved }
    if (editing) {
      // model_key is absent from the update body: the endpoint refuses to
      // repoint an override at another model.
      const { model_key: _unused, ...rest } = overrideBody(draft)
      // The endpoint requires a start on a replacement, so that an omitted one
      // cannot silently move a stored period to the present. The form blocks a
      // blank start while editing; this narrows the type and is the belt to
      // that brace.
      if (rest.effective_from === null) return
      replace.mutate(
        {
          id: editing.id,
          body: { ...rest, effective_from: rest.effective_from },
        },
        onDone,
      )
      return
    }
    create.mutate(overrideBody(draft), onDone)
  }
  // Seeded on mount only, because the caller remounts this on each open. Not a
  // nicety: these values set money, and inheriting the last row's rates into a
  // different model is the expensive kind of mistake.
  const seedUnit = pricingUnitOf(editing?.unit)
  // A stored second of audio has an input and an output rate, as a minute does.
  const audioSecond = (u: PricingUnit) =>
    u === "second" && editing?.unit === u && pricesAudio(editing.rates)
  const twoRates = (u: PricingUnit) => hasOutputRate(u) || audioSecond(u)
  const seed = {
    modelKey: editing?.model_key ?? initialModelKey,
    unit: seedUnit,
    // A request or image rate is shown per thousand, the way it was entered.
    input: rateToInput(
      editing === undefined || seedUnit === "token"
        ? editing?.input_price_per_million
        : toEnteredRate(editing.input_price_per_million, seedUnit),
    ),
    output: rateToInput(
      editing === undefined || seedUnit === "token"
        ? editing?.output_price_per_million
        : twoRates(seedUnit)
          ? toEnteredRate(editing.output_price_per_million, seedUnit)
          : undefined,
    ),
    cacheRead: rateToInput(editing?.cache_read_price_per_million),
    cacheWrite: rateToInput(editing?.cache_write_price_per_million),
    from: toLocalInput(editing?.effective_from),
    to: toLocalInput(editing?.effective_to),
  }
  const [modelKey, setModelKey] = useState(seed.modelKey)
  const [unit, setUnit] = useState<PricingUnit>(seed.unit)
  // Switching the unit swaps the rate fields, and a remounted field must not
  // pull focus out of the radio group the operator is still in.
  const [unitChanged, setUnitChanged] = useState(false)
  const focusFirstRate = editing !== undefined && !unitChanged
  const [input, setInput] = useState(seed.input)
  const [output, setOutput] = useState(seed.output)
  const [cacheRead, setCacheRead] = useState(seed.cacheRead)
  const [cacheWrite, setCacheWrite] = useState(seed.cacheWrite)
  const [from, setFrom] = useState(seed.from)
  const [to, setTo] = useState(seed.to)
  // One predicate naming every field, so what "unsaved" means cannot drift
  // from what the form holds.
  const { isDirty } = useDirtySnapshot({
    modelKey,
    unit,
    input,
    output,
    cacheRead,
    cacheWrite,
    from,
    to,
  })

  const inputRate = parseRate(input)
  const outputRate = parseRate(output)
  const cacheReadRate = parseRate(cacheRead)
  const cacheWriteRate = parseRate(cacheWrite)

  const keyInvalid = !isValidModelKey(modelKey)
  // Judged on the key the request would carry: the one being typed on the add
  // path, and the stored, immutable one on the edit path, where the rule still
  // has to hold for a row saved before it existed.
  const managedReason = managedModelReason({
    modelKey: editing?.model_key ?? modelKey,
    managed,
    isDeploymentOperator: isOperator,
  })
  // An untouched end of the period keeps the stored instant: the inputs hold
  // minutes, and a replacement would otherwise move it.
  const fromSent =
    editing && from === seed.from
      ? editing.effective_from
      : fromLocalInput(from)
  const toSent =
    editing && to === seed.to
      ? (editing.effective_to ?? null)
      : fromLocalInput(to)
  // The typed values, then the instants sent: a clock set back reads one hour
  // twice, so the first can be in order while the second are not.
  const periodReason =
    periodBlockedReason(from, to) ??
    periodBlockedReason(fromSent ?? "", toSent ?? "")
  const fromMs = fromSent === null ? Date.now() : Date.parse(fromSent)
  const toMs = toSent === null ? undefined : Date.parse(toSent)
  const clash =
    keyInvalid || periodReason !== undefined
      ? undefined
      : findOverlapping(existing, {
          modelKey: modelKey.trim(),
          from: fromMs,
          to: toMs,
          excludeId: editing?.id,
        })

  // A request or image price is one rate: there is no output, and no cache. A
  // minute of audio has an output rate, left blank where nothing is made.
  const isTokens = unit === "token"
  const ratesInvalid =
    inputRate === undefined ||
    Number.isNaN(inputRate) ||
    (twoRates(unit) && Number.isNaN(outputRate ?? 0)) ||
    (isTokens &&
      (outputRate === undefined ||
        Number.isNaN(outputRate) ||
        Number.isNaN(cacheReadRate ?? 0) ||
        Number.isNaN(cacheWriteRate ?? 0)))

  // A replacement states the whole row, so the endpoint requires a start: an
  // omitted one would otherwise be defaulted to now and move a stored period.
  const startRequired = editing !== undefined && from.trim() === ""

  // Announced on the Model key control, beside the field it is about, rather
  // than in the paragraph at the foot of the form that carries the period and
  // overlap refusals. The edit path renders no such control, so there it stays
  // in the paragraph instead of going unsaid.
  const keyReason =
    keyInvalid && modelKey.trim() !== ""
      ? "A rate is stored under a 'provider:model' key, so it needs the provider prefix."
      : managedReason
  const blockedReason = keyInvalid
    ? editing
      ? keyReason
      : undefined
    : // On the edit path the key has no control of its own, so the managed
      // refusal is said here or nowhere. It precedes the period checks because
      // it is about the row rather than the dates, and no period fixes it.
      editing && managedReason
      ? managedReason
      : startRequired
        ? "An edit needs a start. Leaving it blank would move this override's period to now."
        : (periodReason ??
          (clash
            ? `This period overlaps an override already stored for ${clash.model_key}. Change the period, or edit that one instead.`
            : undefined))

  const isInvalid =
    keyInvalid ||
    ratesInvalid ||
    startRequired ||
    managedReason !== undefined ||
    blockedReason !== undefined

  const submit = () => {
    if (isInvalid || inputRate === undefined) return
    const sameUnit = editing?.unit === unit
    const tiers = sameUnit ? { pricing_tiers: editing.pricing_tiers } : {}
    if (!isTokens) {
      const block = ratesForUnit(
        inputRate,
        unit,
        sameUnit ? editing.rates : undefined,
      )
      save({
        model_key: modelKey.trim(),
        input_price_per_million: toStoredRate(inputRate, unit),
        output_price_per_million: twoRates(unit)
          ? toStoredRate(outputRate ?? 0, unit)
          : 0,
        cache_read_price_per_million: null,
        cache_write_price_per_million: null,
        effective_from: fromSent,
        effective_to: toSent,
        unit,
        ...tiers,
        ...(block === undefined ? {} : { rates: block }),
      })
      return
    }
    if (outputRate === undefined) return
    save({
      model_key: modelKey.trim(),
      input_price_per_million: inputRate,
      output_price_per_million: outputRate,
      cache_read_price_per_million: Number.isNaN(cacheReadRate ?? 0)
        ? null
        : (cacheReadRate ?? null),
      cache_write_price_per_million: Number.isNaN(cacheWriteRate ?? 0)
        ? null
        : (cacheWriteRate ?? null),
      effective_from: fromSent,
      effective_to: toSent,
      unit,
      ...tiers,
    })
  }

  return (
    <FormDialog
      isOpen={isOpen}
      onOpenChange={onOpenChange}
      size="lg"
      title={editing ? "Edit rate override" : "New rate override"}
      description="What this organization pays for a model, above the deployment's own price list. Requests in the period below are billed at these rates; a model with no override here keeps being priced by the deployment."
      submitLabel={editing ? "Save override" : "Add override"}
      onSubmit={submit}
      isPending={create.isPending || replace.isPending}
      isSubmitDisabled={isInvalid}
      isDirty={isDirty}
      error={editing ? replace.error : create.error}
    >
      {editing ? (
        <div className="flex flex-col gap-1">
          <span className="text-body">Model</span>
          <code className="font-mono text-caption">{editing.model_key}</code>
          <span className="text-caption">
            A model cannot be changed here. Delete this override and add one for
            the other model.
          </span>
        </div>
      ) : (
        // Discovery is operator-only.
        <ModelComboBox
          label="Model key"
          value={modelKey}
          onChange={setModelKey}
          isRequired
          autoFocus
          source="catalog"
          isInvalid={keyReason !== undefined}
          errorMessage={keyReason}
          description="For example openai:gpt-4o. A provider instance name works too."
        />
      )}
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
      {isTokens ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <RateField
            label="Input, per 1M tokens"
            value={input}
            onChange={setInput}
            isRequired
            // The first field on the edit path: the model key's own `Field`, which
            // carries `autoFocus` on the add path, is replaced by a read-only
            // block there, and focus was landing on the frame's Close control.
            autoFocus={focusFirstRate}
          />
          <RateField
            label="Output, per 1M tokens"
            value={output}
            onChange={setOutput}
            isRequired
          />
          <RateField
            label="Cache read, per 1M tokens"
            value={cacheRead}
            onChange={setCacheRead}
            description="Leave blank to price cached reads as fresh input."
          />
          <RateField
            label="Cache write, per 1M tokens"
            value={cacheWrite}
            onChange={setCacheWrite}
            description="Leave blank to price cache writes as fresh input."
          />
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <RateField
            label={
              audioSecond(unit) ? "Audio in, per second" : unitRateLabel(unit)
            }
            value={input}
            onChange={setInput}
            isRequired
            autoFocus={focusFirstRate}
          />
          {twoRates(unit) ? (
            <RateField
              label={
                audioSecond(unit)
                  ? "Audio out, per second"
                  : unitOutputRateLabel(unit)
              }
              value={output}
              onChange={setOutput}
              description="Leave blank where the model makes no audio."
            />
          ) : null}
        </div>
      )}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <TextField
          value={from}
          onChange={setFrom}
          isRequired={editing !== undefined}
          className="flex flex-col gap-1"
        >
          <Label className="text-body">Applies from</Label>
          <Input type="datetime-local" />
          <span className="text-caption">
            {editing
              ? "Required when editing: a replacement states the whole period."
              : "Blank starts it now."}
          </span>
        </TextField>
        <TextField value={to} onChange={setTo} className="flex flex-col gap-1">
          <Label className="text-body">Applies until</Label>
          <Input type="datetime-local" />
          <span className="text-caption">
            Blank leaves it open ended. The end is exclusive, so the next period
            may start at the same moment.
          </span>
        </TextField>
      </div>
      {blockedReason ? (
        <p className="text-sm text-danger">{blockedReason}</p>
      ) : null}
    </FormDialog>
  )
}

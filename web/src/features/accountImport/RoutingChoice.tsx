import type { Dispatch, SetStateAction } from "react"
import { FiAlertTriangle } from "react-icons/fi"
import type { FallbackDecision, ImportPlan, OpenRouterKeyCheck } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { FieldAction } from "@/design-system/forms/FieldAction"
import { RadioGroup } from "@/design-system/forms/RadioGroup"
import { SecretField } from "@/design-system/forms/SecretField"
import { useCheckOpenRouterKey } from "@/shared/api/accountImport"
import { ImportErrorNotice } from "./ImportErrorNotice"
import { formatLimit, maskedTail } from "./planFormat"
import {
  type FallbackChoice,
  hasConnectedProviders,
  routeOf,
} from "./planSelection"

const QUESTION = "How should Otari reach models?"

type PastedKeyFacts = NonNullable<FallbackDecision["pasted_key"]>

/** " (its $50/month limit at OpenRouter applies)" or "". */
function limitNote(key: PastedKeyFacts | OpenRouterKeyCheck): string {
  return key.limit_usd != null
    ? ` (its ${formatLimit(key.limit_usd, key.reset)} limit at OpenRouter applies)`
    : ""
}

/** The separate OpenRouter key's field, its check beside it, and the answer under both. */
function SeparateKeyField({
  choice,
  onChange,
}: {
  choice: FallbackChoice
  onChange: Dispatch<SetStateAction<FallbackChoice>>
}) {
  const check = useCheckOpenRouterKey()
  const result = choice.dedicatedCheck
  const refused = result !== undefined && !result.usable_for_fallback

  const runCheck = () => {
    const key = choice.dedicatedKey.trim()
    if (key === "" || check.isPending) return
    check.mutate(
      { token: key },
      {
        // Against the choice as it is when the answer lands, which may have
        // been changed since, and only for this key.
        onSuccess: (answer) =>
          onChange((current) =>
            current.dedicatedKey.trim() === key
              ? { ...current, dedicatedCheck: answer }
              : current,
          ),
      },
    )
  }

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-col items-start gap-3 sm:flex-row sm:items-end">
        <div className="w-full max-w-md">
          <SecretField
            label="Separate OpenRouter key"
            placeholder="sk-or-v1-…"
            value={choice.dedicatedKey}
            onChange={(dedicatedKey) => {
              check.reset()
              onChange({ ...choice, dedicatedKey, dedicatedCheck: undefined })
            }}
            shouldReserveMessage
            description={
              result?.usable_for_fallback
                ? `A regular key${result.limit_usd != null ? ` with a ${formatLimit(result.limit_usd, result.reset)} limit at OpenRouter` : ""}.`
                : undefined
            }
            isInvalid={refused}
            errorMessage={
              refused
                ? "A management key can't make calls. Paste a regular key."
                : undefined
            }
          />
        </div>
        <FieldAction>
          <Button
            onPress={runCheck}
            isDisabled={choice.dedicatedKey.trim() === ""}
            isPending={check.isPending}
          >
            {check.isPending ? "Checking…" : "Check key"}
          </Button>
        </FieldAction>
      </div>
      <ImportErrorNotice error={check.error} />
    </div>
  )
}

/** Which OpenRouter key Otari uses, inside the Connect OpenRouter option. */
function OpenRouterKeyChoice({
  plan,
  choice,
  onChange,
}: {
  plan: ImportPlan
  choice: FallbackChoice
  onChange: Dispatch<SetStateAction<FallbackChoice>>
}) {
  const decision = plan.fallback
  const pastedTail = maskedTail(decision.pasted_key?.label ?? "")
  if (!decision.pasted_key_usable) {
    return (
      <div className="flex flex-col gap-2 pt-2">
        <p className="text-caption">
          A management key can't make calls. Add a regular OpenRouter key.
        </p>
        <SeparateKeyField choice={choice} onChange={onChange} />
      </div>
    )
  }
  if (choice.keySource === "pasted") {
    return (
      <p className="flex flex-wrap items-center gap-x-3 gap-y-1 pt-1 text-caption">
        <span>
          {"With key "}
          <span className="text-mono-caption">{pastedTail}</span>
        </span>
        <Button
          size="sm"
          onPress={() => onChange({ ...choice, keySource: "dedicated" })}
        >
          Use a separate key
        </Button>
      </p>
    )
  }
  return (
    <div className="flex flex-col gap-2 pt-2">
      <SeparateKeyField choice={choice} onChange={onChange} />
      <div>
        <Button
          size="sm"
          onPress={() => onChange({ ...choice, keySource: "pasted" })}
        >
          {`Use ${pastedTail} instead`}
        </Button>
      </div>
    </div>
  )
}

/**
 * The one real decision on Review, asked as a question: connect OpenRouter
 * (and with which key), use what the workspace already reaches, or connect
 * nothing yet. One help line and one consequence under the options; nothing
 * nested but the separate key's field.
 */
export function RoutingChoice({
  plan,
  choice,
  onChange,
  hasPastedProvider,
  canPasteProvider,
}: {
  plan: ImportPlan
  choice: FallbackChoice
  /** Takes an update function too, which a check that answers late needs. */
  onChange: Dispatch<SetStateAction<FallbackChoice>>
  /** Whether a provider key pasted on this review gives the keys a route. */
  hasPastedProvider: boolean
  /** Whether this plan has provider keys to paste at all. */
  canPasteProvider: boolean
}) {
  const decision = plan.fallback
  const help = canPasteProvider ? (
    <p className="text-caption">
      Provider keys you paste below are separate: Otari calls those providers
      directly.
    </p>
  ) : null

  if (decision.already_configured) {
    return (
      <div className="flex flex-col gap-2">
        <p className="text-body">
          Otari already reaches OpenRouter with a key stored for your
          organization. Nothing changes.
        </p>
        {help}
      </div>
    )
  }

  const route = routeOf(plan, choice)
  const hasProviders = hasConnectedProviders(plan)
  const keyInUse: PastedKeyFacts | OpenRouterKeyCheck | undefined =
    choice.keySource === "pasted"
      ? decision.pasted_key_usable
        ? (decision.pasted_key ?? undefined)
        : undefined
      : choice.dedicatedCheck?.usable_for_fallback
        ? choice.dedicatedCheck
        : undefined

  const setRoute = (next: string) =>
    onChange({ ...choice, enabled: next === "openrouter" })

  return (
    <div className="flex flex-col gap-2">
      <p aria-hidden="true" className="text-emphasis">
        {QUESTION}
      </p>
      <RadioGroup
        label={QUESTION}
        hideLabel
        value={route}
        onChange={setRoute}
        options={[
          {
            value: "openrouter",
            label: hasProviders
              ? "Connect OpenRouter"
              : "Connect OpenRouter (recommended)",
            description:
              "Models no other provider in Otari serves go through OpenRouter, billed to your OpenRouter credit.",
            detail:
              route === "openrouter" ? (
                <OpenRouterKeyChoice
                  plan={plan}
                  choice={choice}
                  onChange={onChange}
                />
              ) : undefined,
          },
          hasProviders
            ? {
                value: "providers",
                label: "Use providers already connected to Otari",
                description:
                  "Billed by each provider. A model none of them serves fails.",
              }
            : {
                value: "keys_only",
                label: "Don't connect OpenRouter",
                description: hasPastedProvider
                  ? "Your new keys call the providers whose keys you paste below. A model none of them serves fails."
                  : "Your new keys can't call a model yet.",
              },
        ]}
      />
      {help}
      {route === "openrouter" && keyInUse ? (
        <p className="text-caption">
          {"Otari stores "}
          <span className="text-mono-caption">
            {maskedTail(keyInUse.label)}
          </span>
          {` for your organization to reach OpenRouter${limitNote(keyInUse)}. If it's revoked or runs out of credit, these calls fail.`}
        </p>
      ) : null}
      {route === "keys_only" && !hasPastedProvider ? (
        <p className="flex items-start gap-2 text-caption text-warning">
          <FiAlertTriangle aria-hidden className="mt-0.5 size-3.5 shrink-0" />
          {canPasteProvider
            ? "Your app would stop working if you switched now. Paste a provider key below, or connect OpenRouter."
            : "Your app would stop working if you switched now. Connect OpenRouter, or add a provider first."}
        </p>
      ) : null}
    </div>
  )
}

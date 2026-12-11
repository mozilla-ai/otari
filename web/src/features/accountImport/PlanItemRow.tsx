import { Link } from "@tanstack/react-router"
import { type ReactNode, useId } from "react"
import type { ImportPlanItem, ModelTranslation } from "@/client"
import { Checkbox } from "@/design-system/forms/Checkbox"
import { SecretField } from "@/design-system/forms/SecretField"
import { Badge } from "@/design-system/indicators/Badge"
import { formatDate, formatNumber } from "@/shared/helpers/format"
import { INLINE_LINK } from "./importFace"
import {
  formatLimit,
  formatMoney,
  maskedTail,
  providerName,
} from "./planFormat"
import { isPasteable, needsOrgWideAck } from "./planSelection"

type PlanSettingTopic = NonNullable<ImportPlanItem["setting"]>["topic"]

const SETTING_LABELS: Record<PlanSettingTopic, string> = {
  presets: "Presets",
  guardrails: "Guardrails",
  members: "Members",
  credits: "Credits",
  usage_history: "Usage history",
}

/** A setting's name as the page says it. */
export function settingLabel(topic: PlanSettingTopic): string {
  return SETTING_LABELS[topic] ?? topic
}

function settingNote(item: ImportPlanItem): ReactNode {
  const setting = item.setting
  if (!setting) return null
  switch (setting.topic) {
    case "presets":
      return "Keep their system prompts and temperature in your code."
    case "guardrails":
      return (
        <>
          OpenRouter guardrails can't be read or converted. Set up Otari's own
          under{" "}
          <Link to="/organization/guardrails" className={INLINE_LINK}>
            Guardrails
          </Link>
          .
        </>
      )
    case "members":
      return (
        <>
          Members aren't moved.{" "}
          <Link to="/organization/members" className={INLINE_LINK}>
            Invite your team
          </Link>{" "}
          in Members & roles.
        </>
      )
    case "credits":
      return setting.credits_usd != null
        ? `Otari doesn't move or refund money. Your ${formatMoney(setting.credits_usd)} stays usable at OpenRouter, including for requests Otari sends there.`
        : "Otari doesn't move or refund money. Your remaining credit stays usable at OpenRouter, including for requests Otari sends there."
    case "usage_history":
      return "Otari starts counting today."
    default:
      return null
  }
}

type DroppedRestriction = NonNullable<
  NonNullable<ImportPlanItem["provider_key"]>["restrictions_dropped"]
>[number]

const DROPPED_RESTRICTION: Record<DroppedRestriction, string> = {
  api_keys: "At OpenRouter only some of your API keys could use it.",
  users: "At OpenRouter only some members could use it.",
  workspace: "At OpenRouter it belonged to one OpenRouter workspace.",
}

/** A before → after pair, the before struck through. */
function Change({ before, after }: { before: string; after: string }) {
  return (
    <p className="text-mono-caption break-words">
      <span className="text-subtle line-through">{before}</span>
      <span aria-hidden="true" className="px-1 text-subtle">
        →
      </span>
      <span className="sr-only"> becomes </span>
      <span>{after}</span>
    </p>
  )
}

function translationNote(translation: ModelTranslation): string {
  switch (translation.change) {
    case "variant_dropped":
      return "Otari picks the provider."
    case "free_to_paid":
      return "No free tier in Otari. The paid model costs money."
    case "latest_alias":
      return "Kept as is. Check it names a model Otari serves."
    case "router_unsupported":
      return "OpenRouter's own router has no match in Otari."
    case "preset_unsupported":
      return "Presets stay at OpenRouter."
    default:
      return ""
  }
}

/** A row's name: a provider key by its provider and masked tail. */
function rowName(item: ImportPlanItem): ReactNode {
  if (item.kind === "provider_key" && item.provider_key) {
    return (
      <>
        {providerName(item)}
        {item.provider_key.label ? (
          <span className="text-mono-caption font-normal text-subtle">
            {` ${maskedTail(item.provider_key.label)}`}
          </span>
        ) : null}
      </>
    )
  }
  if (item.setting) return settingLabel(item.setting.topic)
  if (item.kind === "workspace" && item.workspace)
    return `OpenRouter workspace ${item.workspace.name}`
  return item.title
}

/** "$50/month limit" for a budget row. */
function budgetName(item: ImportPlanItem): string {
  return item.budget
    ? `${formatLimit(item.budget.limit_usd, item.budget.reset)} limit`
    : item.title
}

/** What a budget does when it moves: kept, with usage starting over. */
function BudgetDetail({
  item,
  capsImportedKey,
  staysBehind,
  isSelected,
}: {
  item: ImportPlanItem
  capsImportedKey: boolean
  /** Its key stays at OpenRouter, so the limit stays with it. */
  staysBehind: boolean
  /** Left unchecked, the limit is not imported, which is all there is to say. */
  isSelected: boolean
}) {
  const budget = item.budget
  if (!budget) return null
  const limit = formatLimit(budget.limit_usd, budget.reset)
  if (staysBehind) {
    return (
      <p className="text-caption">{`Its ${limit} limit stays with it at OpenRouter.`}</p>
    )
  }
  if (item.already_imported) {
    return (
      <p className="text-caption">{`${limit} limit already in Otari from an earlier import.`}</p>
    )
  }
  if (!isSelected) return <p className="text-caption">Not imported.</p>
  return (
    <>
      <p className="text-caption">
        {`${limit} limit kept. Usage restarts at $0 today${
          budget.used_usd != null
            ? ` (was ${formatMoney(budget.used_usd)} at OpenRouter)`
            : ""
        }.`}
      </p>
      {budget.includes_byok === false ? (
        <p className="text-caption">
          It also counts calls on your own provider keys, so it can run out
          sooner than at OpenRouter.
        </p>
      ) : null}
      {capsImportedKey ? (
        <p className="text-caption">
          Its key came over in an earlier import, so this sets the limit on that
          Otari key.
        </p>
      ) : null}
    </>
  )
}

/** What a row says under its title. */
function RowDetail({
  item,
  workspaceName,
  capsImportedKey,
  hasStayingBudget,
  movingKeyCount,
  isSelected,
}: {
  item: ImportPlanItem
  workspaceName: string
  capsImportedKey: boolean
  hasStayingBudget: boolean
  movingKeyCount: number | undefined
  isSelected: boolean
}) {
  if (item.key?.expired) {
    return (
      <p className="text-caption">
        {hasStayingBudget
          ? "Expired at OpenRouter, so it is not imported, and neither is its limit."
          : "Expired at OpenRouter, so it is not imported."}
      </p>
    )
  }
  if (item.key && item.already_imported) {
    return (
      <p className="text-caption">
        Already in Otari from an earlier import. Nothing changes.
      </p>
    )
  }
  if (item.key) {
    const from = item.source_workspace
      ? ` from OpenRouter workspace ${item.source_workspace}`
      : ""
    return (
      <>
        <p className="text-caption">
          {item.key.label ? (
            <>
              Same name, new secret. Replaces{" "}
              <span className="text-mono-caption">
                {maskedTail(item.key.label)}
              </span>
              {`${from}.`}
            </>
          ) : (
            `Same name, new secret${from}.`
          )}
        </p>
        {item.key.expiry_clamped && item.key.expires_at ? (
          <p className="text-caption">
            {`Expires ${formatDate(item.key.expires_at)}, the longest this deployment allows.`}
          </p>
        ) : null}
      </>
    )
  }
  if (item.budget) {
    return (
      <BudgetDetail
        item={item}
        capsImportedKey={capsImportedKey}
        staysBehind={item.status === "stays_behind"}
        isSelected={isSelected}
      />
    )
  }
  if (item.provider_key) {
    const detail = item.provider_key
    return (
      <>
        {detail.fit === "needs_settings" ? (
          <p className="text-caption">
            It needs more than a key. Add it under{" "}
            <Link to="/organization/provider-keys" className={INLINE_LINK}>
              Providers
            </Link>
            .
          </p>
        ) : null}
        {detail.fit === "unsupported" ? (
          <p className="text-caption">Otari can't call this provider yet.</p>
        ) : null}
        {(detail.restrictions_dropped ?? []).map((restriction) => (
          <p key={restriction} className="text-caption">
            {DROPPED_RESTRICTION[restriction]}
          </p>
        ))}
        {(detail.allowed_models ?? []).length > 0 ? (
          <div className="flex flex-col gap-1">
            <p className="text-caption">
              Otari offers only these models on the key:
            </p>
            {(detail.allowed_models ?? []).map((translation) =>
              translation.before === translation.after ? (
                <p key={translation.before} className="text-mono-caption">
                  {translation.after}
                </p>
              ) : (
                <div key={translation.before}>
                  <Change
                    before={translation.before}
                    after={translation.after}
                  />
                  {translationNote(translation) ? (
                    <p className="text-caption text-subtle">
                      {translationNote(translation)}
                    </p>
                  ) : null}
                </div>
              ),
            )}
          </div>
        ) : null}
      </>
    )
  }
  if (item.workspace) {
    const count = movingKeyCount ?? item.workspace.key_count
    const into = workspaceName
      ? `your Otari workspace ${workspaceName}`
      : "the selected Otari workspace"
    return (
      <p className="text-caption">
        {count === 0
          ? "None of its keys move this time."
          : `${formatNumber(count)} ${count === 1 ? "key goes" : "keys go"} into ${into}.`}
      </p>
    )
  }
  if (item.setting) {
    return <p className="text-caption">{settingNote(item)}</p>
  }
  return null
}

/** A key's own limit, as one control inside the key's row. */
interface PairedBudget {
  item: ImportPlanItem
  isSelected: boolean
  onSelectedChange: (isSelected: boolean) => void
}

/**
 * One row of the plan: a checkbox where it can be chosen, the title, what
 * changes, a key's limit beside it, and, for a provider key OpenRouter keeps
 * hidden, a field to paste it.
 */
export function PlanItemRow({
  item,
  workspaceName,
  capsImportedKey,
  budget,
  isSelected,
  onSelectedChange,
  secret,
  onSecretChange,
  movingKeyCount,
  needsAcknowledgement,
  isAcknowledged,
  onAcknowledgedChange,
}: {
  item: ImportPlanItem
  /** The Otari workspace the keys go into, named on workspace rows. */
  workspaceName: string
  /** A budget row whose key an earlier import already created. */
  capsImportedKey: boolean
  /** The key's own limit, shown and chosen in the key's row. */
  budget?: PairedBudget
  isSelected: boolean
  onSelectedChange: (isSelected: boolean) => void
  secret: string
  onSecretChange: (secret: string) => void
  /**
   * For an OpenRouter workspace row, how many of its selected keys this
   * import moves, where the plan says which keys came from it.
   */
  movingKeyCount?: number
  /** A secret is pasted, and the access it needs is not yet allowed. */
  needsAcknowledgement: boolean
  /** A restricted provider key's "Allow organization-wide access". */
  isAcknowledged: boolean
  onAcknowledgedChange: (isAcknowledged: boolean) => void
}) {
  const detailId = useId()
  const budgetDetailId = useId()
  const pasteable = isPasteable(item)
  // A provider key to paste has no checkbox: the pasted key is the choice, so
  // nothing reads as chosen that the import won't create.
  const hasCheckbox =
    !pasteable &&
    (item.kind === "key" ||
      item.kind === "budget" ||
      item.kind === "provider_key") &&
    (item.selectable || item.already_imported)
  const ackHelpId = useId()
  const ackErrorId = useId()
  const name = rowName(item)

  const marks = (
    <>
      {item.already_imported ? (
        <Badge tone="muted">Already imported</Badge>
      ) : null}
      {item.provider_key?.fit === "needs_settings" ? (
        <Badge tone="warn">Needs settings</Badge>
      ) : null}
    </>
  )
  const label = <span className="text-emphasis wrap-anywhere">{name}</span>

  return (
    <li className="flex flex-col gap-2 border-t border-border-subtle py-3 first:border-t-0">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        {hasCheckbox ? (
          <Checkbox
            isSelected={isSelected}
            onChange={onSelectedChange}
            isDisabled={!item.selectable}
            ariaDescribedBy={detailId}
          >
            {label}
          </Checkbox>
        ) : (
          label
        )}
        {marks}
      </div>
      <div
        id={detailId}
        className={`flex flex-col gap-1 ${hasCheckbox ? "pl-6" : ""}`}
      >
        <RowDetail
          item={item}
          workspaceName={workspaceName}
          capsImportedKey={capsImportedKey}
          hasStayingBudget={budget !== undefined}
          movingKeyCount={movingKeyCount}
          isSelected={isSelected}
        />
      </div>
      {budget && !item.key?.expired && item.status !== "stays_behind" ? (
        <div className="flex flex-col gap-1 pl-6">
          <Checkbox
            isSelected={budget.isSelected}
            onChange={budget.onSelectedChange}
            isDisabled={!budget.item.selectable}
            ariaDescribedBy={budgetDetailId}
          >
            <span className="text-body">{budgetName(budget.item)}</span>
          </Checkbox>
          <div id={budgetDetailId} className="flex flex-col gap-1 pl-6">
            <BudgetDetail
              item={budget.item}
              capsImportedKey={false}
              staysBehind={false}
              isSelected={budget.isSelected}
            />
          </div>
        </div>
      ) : null}
      {pasteable ? (
        <div className="flex flex-col gap-2 pl-6">
          <SecretField
            label={`Paste your ${providerName(item)} key (optional)`}
            value={secret}
            onChange={onSecretChange}
            description={`OpenRouter hides the key itself. Paste it to call ${providerName(item)} directly.`}
          />
          {needsOrgWideAck(item) ? (
            <div className="flex flex-col gap-1">
              <Checkbox
                isSelected={isAcknowledged}
                onChange={onAcknowledgedChange}
                ariaDescribedBy={
                  needsAcknowledgement
                    ? `${ackErrorId} ${ackHelpId}`
                    : ackHelpId
                }
              >
                <span className="text-body">
                  Allow organization-wide access
                </span>
              </Checkbox>
              <p id={ackHelpId} className="pl-6 text-caption">
                This key can be used by every workspace in your Otari
                organization.
              </p>
              {needsAcknowledgement ? (
                <p id={ackErrorId} className="pl-6 text-caption text-danger">
                  {`Allow organization-wide access, or this ${providerName(item)} key isn't stored.`}
                </p>
              ) : null}
            </div>
          ) : null}
        </div>
      ) : null}
    </li>
  )
}

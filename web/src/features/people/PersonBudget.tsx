import { Link } from "@tanstack/react-router"
import { type ReactNode, useState } from "react"
import type { OrganizationSpendCeiling } from "@/client"
import { Button } from "@/design-system/actions/Button"
import { ErrorBanner } from "@/design-system/feedback/ErrorBanner"
import { InfoBanner } from "@/design-system/feedback/InfoBanner"
import { Collection } from "@/design-system/layout/Collection"
import { SpendMeter } from "@/design-system/metrics/SpendMeter"
import { isInheritedMember } from "@/features/people/addPeople"
import { runsOutAt } from "@/features/people/forecast"
import { type PersonRow, rosterLimits } from "@/features/people/people"
import { ruleIdForCeiling } from "@/features/rules/rules"
import { limitDialogCopy } from "@/features/spend/limitCopy"
import {
  type AppliedLimit,
  type LimitCeiling,
  type LimitTarget,
  limitLine,
  limitsOnPerson,
  type RowLimits,
  resetEndedPeriods,
} from "@/features/spend/limits"
import { SetLimitDialog } from "@/features/spend/SetLimitDialog"
import { useOwnSpendCeilings } from "@/shared/api/budgets"
import { useOrganizationContext } from "@/shared/api/organizations"
import { Band } from "@/shared/components/Band"
import { formatUsd } from "@/shared/helpers/format"
import { useSelectedWorkspace } from "@/shared/hooks/SelectedWorkspace"

const DAY = new Intl.DateTimeFormat("en-US", {
  weekday: "long",
  month: "short",
  day: "numeric",
})

/**
 * The spend rule that applies to one person: the limit closest to its cap of
 * every one that reaches them, how much of it is gone, and when it runs out at
 * the pace of its period so far. Owners and admins set or change their own
 * limit here. Anyone else reads the same of themselves, and of a teammate what
 * the roster gives them: the amount on the person in each workspace, and
 * nothing of its period or what is left.
 */
export function PersonBudget({
  person,
  ceilings,
  isReadFailed = false,
}: {
  person: PersonRow
  /** Every ceiling, for a caller who may read them; undefined otherwise. */
  ceilings: readonly OrganizationSpendCeiling[] | undefined
  /**
   * A read behind the page failed, so the limit shown may not be the one the
   * person has, and setting one could add a second.
   */
  isReadFailed?: boolean
}) {
  const [now] = useState(() => Date.now())
  const [editing, setEditing] = useState<LimitTarget>()
  const first = person.name.split(" ")[0]
  const memberId = person.member.organization_member_id
  const context = useOrganizationContext()
  const isSelf =
    Boolean(memberId) && memberId === context.data?.organization_member_id
  const own = useOwnSpendCeilings(ceilings === undefined && isSelf)
  const { selected } = useSelectedWorkspace()
  const inherited =
    selected && isInheritedMember(person.member, selected.workspace_id)
      ? {
          as: `organization ${person.role}`,
          note: `A limit for each person added to ${selected.name} does not apply to them`,
        }
      : undefined

  // Until the caller is known, the page could be theirs.
  if (ceilings === undefined && context.isPending) {
    return <Band title="Spend limit">{null}</Band>
  }

  if (ceilings === undefined && isSelf) {
    return (
      <Band
        title="Spend limit"
        description="The spend limit that applies to you."
      >
        {own.data ? (
          <LimitSummary
            limits={limitsOnPerson(
              resetEndedPeriods(own.data, now),
              person.member,
            )}
            who="you"
            name="Your"
            now={now}
          />
        ) : (
          <ErrorBanner error={own.error} />
        )}
      </Band>
    )
  }

  if (ceilings === undefined) {
    // What the roster gives anyone: the amount on them in each workspace.
    const amounts = rosterLimits(person.member)
    return (
      <Band
        title="Spend limit"
        description="Each workspace’s limit for each person added to it."
      >
        {amounts.length > 0 ? (
          <Collection as="ul">
            {amounts.map((one) => (
              <li
                key={one.workspaceId}
                className="otari-gutter flex min-h-11 items-center gap-4 py-2"
              >
                <span className="w-64 min-w-0 wrap-anywhere text-body">
                  {one.team}
                </span>
                <span className="text-mono-caption text-foreground">
                  {formatUsd(one.amount)}
                </span>
              </li>
            ))}
          </Collection>
        ) : inherited ? null : (
          <p className="text-body text-muted">
            No workspace sets a limit for each person added to it.
          </p>
        )}
        {inherited ? (
          <p className="text-body text-muted">
            {inherited.note}: {inherited.as}.
          </p>
        ) : null}
        <InfoBanner>
          Only owners and admins can see each limit’s name, how often it resets
          and how much is used.
        </InfoBanner>
      </Band>
    )
  }

  const limits = limitsOnPerson(ceilings, person.member)
  const binding = limits.binding
  const target: LimitTarget | undefined = memberId
    ? {
        scope: "org_member",
        scopeId: memberId,
        name: person.name,
        own: limits.own,
      }
    : undefined
  return (
    <Band
      title="Spend limit"
      description="The spend limit that applies to this person."
      action={
        target && !isReadFailed ? (
          <Button onPress={() => setEditing(target)}>
            {limits.own ? "Change spend limit" : "Set spend limit"}
          </Button>
        ) : undefined
      }
    >
      {isReadFailed && !binding ? null : inherited &&
        !binding &&
        !limits.hasOtherLimit ? (
        <p className="text-body text-muted">
          No personal limit: {inherited.as}. {inherited.note}.
        </p>
      ) : (
        <LimitSummary
          limits={limits}
          who={first}
          name={`${person.name}’s`}
          now={now}
          title={(limit) => (
            <Link
              to="/guardrails/$id"
              params={{ id: ruleIdForCeiling(limit.ceiling) }}
              className="w-fit text-emphasis underline underline-offset-2 max-sm:inline-flex max-sm:min-h-11 max-sm:items-center"
            >
              {limit.ceiling.name ?? "Spend limit"}
              {limit.origin ? `, ${limit.origin}` : ""}
            </Link>
          )}
        />
      )}
      {inherited && (binding || limits.hasOtherLimit) ? (
        <p className="text-caption">
          {inherited.note}: {inherited.as}.
        </p>
      ) : null}
      {editing ? (
        <SetLimitDialog
          key={editing.scopeId}
          target={editing}
          {...limitDialogCopy(editing)}
          onClose={() => setEditing(undefined)}
        />
      ) : null}
    </Band>
  )
}

/**
 * The limit closest to its cap among `limits`, how much of it is gone and when
 * it runs out at its period's pace. `title` names it; without one it is named
 * by where it comes from, for a reader who cannot open it.
 */
function LimitSummary<C extends LimitCeiling>({
  limits,
  who,
  name,
  now,
  title,
}: {
  limits: RowLimits<C>
  /** Whom the limits reach: "Wei", or "you". */
  who: string
  /** Whose spend the meter shows: "Wei Zhang’s", or "Your". */
  name: string
  now: number
  title?: (limit: AppliedLimit<C>) => ReactNode
}) {
  const binding = limits.binding
  if (!binding) {
    return (
      <p className="text-body text-muted">
        {who === "you"
          ? "No spend limit is set on you."
          : `No spend limit applies to ${who}.`}
      </p>
    )
  }
  const outAt = runsOutAt({
    spent: binding.spent,
    max: binding.max,
    periodStart: binding.ceiling.period_start,
    periodEnd: binding.ceiling.period_end,
    now,
  })
  return (
    <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
      <div className="flex min-w-0 flex-col gap-1">
        {title ? (
          title(binding)
        ) : (
          <span className="text-emphasis">
            {binding.origin ? `Your limit ${binding.origin}` : "Your limit"}
          </span>
        )}
        <span className="text-caption">
          {limits.count > 1
            ? `The tightest of ${limits.count} limits that reach ${who}. `
            : ""}
          {binding.max <= 0
            ? "The limit is $0: nothing may be spent, so every request is refused."
            : outAt === undefined
              ? "On pace to stay under the limit this period."
              : outAt <= now
                ? "The limit is used up; requests are refused until it resets."
                : `At this period’s pace the limit runs out ${DAY.format(outAt)}.`}
        </span>
      </div>
      <div className="flex shrink-0 flex-col gap-1.5 md:w-72">
        <SpendMeter
          spent={binding.spent}
          allocated={binding.max}
          ariaLabel={`${name} spend against the limit`}
          className="w-full"
        />
        <span className="text-caption tabular-nums">{limitLine(binding)}</span>
      </div>
    </div>
  )
}

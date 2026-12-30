/**
 * One registry of guardrails over the stores that hold them today, apart: spend
 * ceilings and the budgets behind them, model and tool allow-lists on keys,
 * and the organization's content moderation. Each becomes a row with a type,
 * who it applies to, where it is enforced and how. Hook gates live in each
 * repository's `.otari/` directory and no store lists them, so they have no
 * rows. Code names say "rule" for a guardrail.
 *
 * Only owners and admins read the ceilings, budgets and moderation
 * (`buildRules`). Anyone else reads what the server gives them
 * (`buildMemberRules`): each person's per-workspace ceiling amount on the
 * roster, the per-person default of their own workspaces, and their own keys.
 */

import type {
  ApiKey,
  OrganizationBudget,
  OrganizationGuardrail,
  OrganizationMember,
  OrganizationSpendCeiling,
  Workspace,
  WorkspaceBudgetDefault,
} from "@/client"
import { limitLabel } from "@/features/budgets/organizationBudget"
import { keyState } from "@/features/keys/keyList"
import { attributionId } from "@/features/organization/attribution"
import { memberLabel } from "@/features/organization/roles"
import type { LimitScope, LimitTarget } from "@/features/spend/limits"
import { limitsOn, perWords, resetEndedPeriods } from "@/features/spend/limits"
import { keyName } from "@/features/spend/names"
import { formatUsd } from "@/shared/helpers/format"
import { providerDisplayName } from "@/shared/helpers/providers"

export type RuleType = "access" | "spend" | "data"
/** A budget or an allow-list only enforces; content moderation blocks or monitors. */
export type RuleMode = "Enforce" | "Block" | "Monitor" | "Off"

export const RULE_TYPE_LABEL: Record<RuleType, string> = {
  spend: "Budget",
  access: "Model & provider access",
  data: "Content moderation",
}

export function rulesOfType(rules: readonly Rule[], type: RuleType): Rule[] {
  return rules.filter((rule) => rule.type === type)
}

/** Whose requests a rule reaches, as the usage log filters them. */
export interface RuleSubject {
  userIds?: string[]
  apiKeyIds?: string[]
  workspaceId?: string
  /** The whole organization, read unfiltered; no id at all is nobody. */
  everyone?: true
}

/** Who a rule reaches, as the Applies to cell shows it. */
export type RuleScope =
  | { kind: "everyone"; organization?: string }
  | { kind: "team"; team: string }
  | { kind: "teams"; teams: string[] }
  | {
      kind: "each"
      teams: string[]
      count: number
      includesYou: boolean
      /** The teams hand it to each person added, rather than it being picked for some. */
      isDefault: boolean
    }
  | {
      kind: "person"
      name: string
      avatarUserId?: string
      avatarFace?: number | null
    }
  /** A key the caller cannot read has no name to show. */
  | { kind: "key"; name?: string }

/** One person a per-person rule reaches, on the roster today. */
export interface RulePerson {
  name: string
  /** The id the usage log and sessions use. */
  userId: string | null
  /** Their login id, which picks their avatar. */
  avatarUserId?: string
  /** The face they picked, if any. */
  avatarFace?: number | null
  /** Their membership, which their person page is under. */
  memberId?: string
  team: string
  /** Their own count against the limit, all their workspaces together; owners and admins only. */
  spent?: number
  /**
   * The placement closest to its own ceiling. Each workspace enforces its own,
   * so what they have left is that one's, not the sum's.
   */
  peak?: { spent: number; max: number }
  isYou: boolean
}

interface SpendFigures {
  /** The dollar cap, or null for a budget that caps only tokens or requests. */
  max: number | null
  /** Every cap it holds, in words: "$50.00", "1,000,000 tokens + 500 requests". */
  caps: string
  /** "a week", "a month", "every 10 days", or "" where it is not known. */
  per: string
  /** A limit each person has to themselves, rather than one shared. */
  isEach: boolean
  /** Spent this period; for a per-person rule, everyone's together. Owners and admins only. */
  spent?: number
  /** Spent over the limit; for a per-person rule, the highest placement's share. */
  used?: number
  /** The spend `used` is the share of: the limit's, or the highest placement's. */
  usedSpent?: number
  /** The ceiling `usedSpent` is counted against, where it is not `max`. */
  usedMax?: number
  /** What the limit dialog changes, where this page can change it. */
  target?: LimitTarget
}

/** A workspace's per-person default, where a per-person rule is one. */
export interface TeamDefault {
  workspaceId: string
  team: string
  policyId: string
  budgetId: string
  max: number | null
  /** How often each person's limit resets. */
  period: Pick<
    WorkspaceBudgetDefault,
    "reset_alignment" | "budget_duration_sec"
  >
  /** Every workspace handing this budget out, this one first. */
  workspaces: { workspaceId: string; team: string; policyId: string }[]
}

/**
 * How much of a limit is spent, as `SpendMeter` reads it: against a $0 limit,
 * any spend is all of it.
 */
export function shareOf(spent: number, max: number): number {
  return max > 0 ? spent / max : spent > 0 ? 1 : 0
}

export interface Rule {
  id: string
  name: string
  type: RuleType
  scope: RuleScope
  mode: RuleMode
  subject: RuleSubject
  spend?: SpendFigures
  /** For an access rule: the lists, or null where any is allowed. */
  access?: { models: string[] | null; tools: string[] | null }
  /** Everyone a per-person rule reaches who is still in the organization. */
  people?: RulePerson[]
  /** People who left and still carry the rule's ceiling. */
  formerCount?: number
  teamDefault?: TeamDefault
  /** What the control plane stores for the rule, where the caller may read it. */
  definition?: unknown
  createdAt?: string
  updatedAt?: string
}

export interface WorkspaceDefaultRow {
  workspaceId: string
  default: WorkspaceBudgetDefault
}

export interface RuleSources {
  ceilings: readonly OrganizationSpendCeiling[]
  budgets: readonly Pick<OrganizationBudget, "budget_id" | "name">[]
  members: readonly OrganizationMember[]
  keys: readonly ApiKey[]
  workspaces: readonly Workspace[]
  guardrails: readonly OrganizationGuardrail[]
  defaults: readonly WorkspaceDefaultRow[]
  organizationName?: string
  /** When the spend is read: a period that ended before it reads as nothing spent. */
  now: number
}

interface MemberRuleSources
  extends Pick<RuleSources, "members" | "keys" | "defaults" | "now"> {
  /** The caller's membership, so the rows they are under can say so. */
  callerMemberId?: string
}

/** The rule a ceiling belongs to: a per-person ceiling is one of its budget's. */
export function ruleIdForCeiling(
  ceiling: Pick<OrganizationSpendCeiling, "id" | "scope_type" | "budget_id">,
): string {
  return ceiling.scope_type === "workspace_member"
    ? `spend-each-${ceiling.budget_id}`
    : `spend-${ceiling.id}`
}

const defaultRowOf = (
  defaults: readonly WorkspaceDefaultRow[],
  budgetId: string,
) =>
  defaults.find(
    (one) =>
      one.default.budget_id === budgetId &&
      one.default.provider_key_id === null,
  )

/** Whether every workspace these placements are in hands the budget out itself. */
const isDefaultWherePlaced = (
  defaults: readonly WorkspaceDefaultRow[],
  budgetId: string,
  placements: readonly Placement[],
) =>
  placements.length > 0 &&
  placements.every((placed) =>
    defaults.some(
      (one) =>
        one.workspaceId === placed.workspaceId &&
        one.default.budget_id === budgetId &&
        one.default.provider_key_id === null,
    ),
  )

/** The default a budget is, if a workspace hands it to each person. */
function defaultFor(
  defaults: readonly WorkspaceDefaultRow[],
  budgetId: string,
  teamName: (workspaceId: string) => string,
): TeamDefault | undefined {
  const rows = defaults.filter(
    (one) =>
      one.default.budget_id === budgetId &&
      one.default.provider_key_id === null,
  )
  const [row] = rows
  if (!row) return undefined
  return {
    workspaceId: row.workspaceId,
    team: teamName(row.workspaceId),
    policyId: row.default.id,
    budgetId,
    max: row.default.max_budget,
    period: {
      reset_alignment: row.default.reset_alignment,
      budget_duration_sec: row.default.budget_duration_sec,
    },
    workspaces: rows.map((one) => ({
      workspaceId: one.workspaceId,
      team: teamName(one.workspaceId),
      policyId: one.default.id,
    })),
  }
}

/** A key that is disabled or past its expiry is refused whatever it allows, so it enforces nothing. */
function keyAccessRules(keys: readonly ApiKey[], now: number): Rule[] {
  return keys.flatMap((key): Rule[] => {
    if (
      keyState(key, now) !== "active" ||
      (!key.allowed_models && !key.allowed_tools)
    ) {
      return []
    }
    const name = keyName(key)
    const scope: RuleScope = { kind: "key", name }
    return [
      {
        id: `access-key-${key.id}`,
        name: `${name}: allowed models and tools`,
        type: "access",
        scope,
        mode: "Enforce",
        subject: { apiKeyIds: [key.id] },
        access: { models: key.allowed_models, tools: key.allowed_tools },
        definition: {
          allowed_models: key.allowed_models,
          allowed_tools: key.allowed_tools,
        },
        createdAt: key.created_at,
      },
    ]
  })
}

interface Placement {
  member: OrganizationMember
  workspaceId: string
  team: string
  /** This placement's own count, where the caller may read it. */
  spent?: number
  /** This placement's own ceiling, where the caller may read it. */
  max?: number
}

/** One row per person, their teams joined, in name order. */
function peopleOf(
  placements: readonly Placement[],
  callerMemberId: string | undefined,
): RulePerson[] {
  const byMember = new Map<string, RulePerson>()
  for (const placement of placements) {
    const { member } = placement
    const key = member.organization_member_id ?? memberLabel(member)
    const spent = placement.spent
    const peak =
      spent !== undefined && placement.max !== undefined
        ? { spent, max: placement.max }
        : undefined
    const seen = byMember.get(key)
    if (seen) {
      seen.team = `${seen.team}, ${placement.team}`
      if (spent !== undefined) seen.spent = (seen.spent ?? 0) + spent
      if (
        peak &&
        (!seen.peak ||
          shareOf(peak.spent, peak.max) >
            shareOf(seen.peak.spent, seen.peak.max))
      ) {
        seen.peak = peak
      }
      continue
    }
    byMember.set(key, {
      name: memberLabel(member),
      userId: attributionId(member),
      avatarUserId: member.user_id ?? undefined,
      avatarFace: member.avatar_face,
      memberId: member.organization_member_id ?? undefined,
      team: placement.team,
      spent,
      peak,
      isYou:
        callerMemberId !== undefined &&
        member.organization_member_id === callerMemberId,
    })
  }
  return [...byMember.values()].sort((a, b) => a.name.localeCompare(b.name))
}

const uniqueTeams = (placements: readonly Placement[]) => [
  ...new Set(placements.map((one) => one.team)),
]

export const moderationRuleId = (guardrailId: string) => `data-${guardrailId}`

/** Who a moderation guardrail reaches: the whole organization, or its workspaces. */
export function moderationScope(
  guardrail: Pick<
    OrganizationGuardrail,
    "applies_to_all_workspaces" | "workspace_ids"
  >,
  teamName: (workspaceId: string) => string,
  organizationName: string | undefined,
): RuleScope {
  return guardrail.applies_to_all_workspaces
    ? { kind: "everyone", organization: organizationName }
    : { kind: "teams", teams: guardrail.workspace_ids.map(teamName) }
}

/** Every rule, as an owner or admin reads them. */
export function buildRules(sources: RuleSources): Rule[] {
  const ceilings = resetEndedPeriods(sources.ceilings, sources.now)
  const workspaceName = new Map(
    sources.workspaces.map((one) => [one.id, one.name]),
  )
  const teamName = (id: string) => workspaceName.get(id) ?? "A workspace"
  const budgetName = new Map(
    sources.budgets.map((one) => [one.budget_id, one.name]),
  )
  const active = sources.members.filter((one) => one.status === "active")
  const byMemberId = new Map(
    active.flatMap((member) =>
      member.organization_member_id
        ? [[member.organization_member_id, member] as const]
        : [],
    ),
  )
  const byPlacement = new Map(
    active.flatMap((member) =>
      (member.workspaces ?? []).map(
        (place) =>
          [
            place.workspace_member_id,
            {
              member,
              workspaceId: place.workspace_id,
              team: place.workspace_name,
            },
          ] as const,
      ),
    ),
  )
  const keyById = new Map(sources.keys.map((key) => [key.id, key]))

  const rules: Rule[] = []
  const perPersonGroups = new Map<string, OrganizationSpendCeiling[]>()

  for (const ceiling of ceilings) {
    // Every ceiling is listed, a $0 one and one capping only tokens or
    // requests included: each refuses requests.
    if (ceiling.scope_type === "workspace_member") {
      const group = perPersonGroups.get(ceiling.budget_id) ?? []
      group.push(ceiling)
      perPersonGroups.set(ceiling.budget_id, group)
      continue
    }
    const name =
      ceiling.name || budgetName.get(ceiling.budget_id) || "Spend limit"
    let scope: RuleScope = { kind: "everyone" }
    let subject: RuleSubject = {}
    let targetName = name
    let limitScope: LimitScope | undefined
    if (ceiling.scope_type === "organization") {
      limitScope = "organization"
      scope = { kind: "everyone", organization: sources.organizationName }
      subject = { everyone: true }
      targetName = sources.organizationName ?? "the organization"
    } else if (ceiling.scope_type === "workspace") {
      limitScope = "workspace"
      const team = teamName(ceiling.scope_id)
      scope = { kind: "team", team }
      subject = { workspaceId: ceiling.scope_id }
      targetName = team
    } else if (ceiling.scope_type === "org_member") {
      limitScope = "org_member"
      const member = byMemberId.get(ceiling.scope_id)
      const who = member ? memberLabel(member) : "A former member"
      scope = {
        kind: "person",
        name: who,
        avatarUserId: member?.user_id ?? undefined,
        avatarFace: member?.avatar_face,
      }
      const userId = member ? attributionId(member) : null
      subject = userId ? { userIds: [userId] } : {}
      targetName = who
    } else if (ceiling.scope_type === "api_token") {
      limitScope = "api_token"
      const listed = keyById.get(ceiling.scope_id)
      const key = listed ? keyName(listed) : undefined
      scope = { kind: "key", name: key }
      subject = { apiKeyIds: [ceiling.scope_id] }
      targetName = key ?? "this API key"
    }
    rules.push({
      id: ruleIdForCeiling(ceiling),
      name,
      type: "spend",
      scope,
      mode: "Enforce",
      subject,
      spend: {
        max: ceiling.max_budget,
        caps: limitLabel(ceiling),
        spent: ceiling.current_spend,
        ...(ceiling.max_budget === null
          ? {}
          : {
              used: shareOf(ceiling.current_spend, ceiling.max_budget),
              usedSpent: ceiling.current_spend,
            }),
        per: perWords(ceiling),
        isEach: false,
        // The limit dialog writes a dollar amount, so a ceiling without one
        // is not changed from here: it would gain a cap it never had.
        target:
          limitScope &&
          ceiling.provider_key_id === null &&
          ceiling.max_budget !== null
            ? {
                scope: limitScope,
                scopeId: ceiling.scope_id,
                name: targetName,
                own: limitsOn(ceilings, limitScope, ceiling.scope_id).own,
              }
            : undefined,
      },
      definition: ceiling,
      createdAt: ceiling.created_at,
      updatedAt: ceiling.updated_at,
    })
  }

  for (const [budgetId, group] of perPersonGroups) {
    const [first] = group
    if (!first) continue
    const max = first.max_budget
    const placed = group.flatMap((one): Placement[] => {
      const found = byPlacement.get(one.scope_id)
      return found
        ? [
            {
              ...found,
              spent: one.current_spend,
              max: one.max_budget ?? max ?? undefined,
            },
          ]
        : []
    })
    const people = peopleOf(placed, undefined)
    // With nobody left under it, a default still reaches whoever is added next.
    const givenIn =
      placed.length === 0
        ? (defaultFor(sources.defaults, budgetId, teamName)?.workspaces ?? [])
        : []
    const scope: RuleScope = {
      kind: "each",
      teams:
        givenIn.length > 0
          ? givenIn.map((one) => one.team)
          : uniqueTeams(placed),
      count: people.length,
      includesYou: people.some((one) => one.isYou),
      isDefault:
        givenIn.length > 0 ||
        isDefaultWherePlaced(sources.defaults, budgetId, placed),
    }
    const highest = people.reduce<{ spent: number; max: number } | undefined>(
      (top, one) =>
        one.peak &&
        (!top ||
          shareOf(one.peak.spent, one.peak.max) > shareOf(top.spent, top.max))
          ? one.peak
          : top,
      undefined,
    )
    rules.push({
      id: ruleIdForCeiling(first),
      name: budgetName.get(budgetId) || first.name || "Spend limit per person",
      type: "spend",
      scope,
      mode: "Enforce",
      subject: {
        userIds: people.flatMap((one) => (one.userId ? [one.userId] : [])),
      },
      spend: {
        max,
        caps: limitLabel(first),
        per: perWords(first),
        isEach: true,
        spent: people.reduce((sum, one) => sum + (one.spent ?? 0), 0),
        ...(max === null
          ? {}
          : {
              used: highest ? shareOf(highest.spent, highest.max) : 0,
              usedSpent: highest?.spent ?? 0,
              usedMax: highest?.max ?? max,
            }),
      },
      people,
      formerCount: group.length - placed.length,
      // The default dialog writes a dollar amount, so a budget without one is
      // not changed for everyone from here, as a ceiling's limit is not.
      teamDefault:
        max === null
          ? undefined
          : defaultFor(sources.defaults, budgetId, teamName),
      definition: group,
      createdAt: first.created_at,
      updatedAt: first.updated_at,
    })
  }

  rules.push(...keyAccessRules(sources.keys, sources.now))

  for (const guardrail of sources.guardrails) {
    rules.push({
      id: moderationRuleId(guardrail.id),
      name: guardrail.profile,
      type: "data",
      scope: moderationScope(guardrail, teamName, sources.organizationName),
      mode: !guardrail.enabled
        ? "Off"
        : guardrail.mode === "block"
          ? "Block"
          : "Monitor",
      subject: {},
      definition: guardrail,
      createdAt: guardrail.created_at,
      updatedAt: guardrail.updated_at,
    })
  }

  return rules.sort((a, b) => a.name.localeCompare(b.name))
}

/**
 * The rules a member or viewer may read: one per budget the roster's
 * per-workspace ceilings point at, named and timed where it is a default of a
 * workspace they are in, and their own keys' allow-lists. How much of any
 * limit is spent is not given to them, so none is shown.
 */
export function buildMemberRules(sources: MemberRuleSources): Rule[] {
  const groups = new Map<string, { max: number; placements: Placement[] }>()
  const teamName = new Map<string, string>()
  for (const member of sources.members) {
    if (member.status !== "active") continue
    for (const place of member.workspaces ?? []) {
      teamName.set(place.workspace_id, place.workspace_name)
      const ceiling = place.ceiling
      if (typeof ceiling?.max_budget !== "number") continue
      const group = groups.get(ceiling.budget_id) ?? {
        max: ceiling.max_budget,
        placements: [],
      }
      group.placements.push({
        member,
        workspaceId: place.workspace_id,
        team: place.workspace_name,
      })
      groups.set(ceiling.budget_id, group)
    }
  }

  const rules: Rule[] = []
  for (const [budgetId, { max, placements }] of groups) {
    const teams = uniqueTeams(placements)
    const people = peopleOf(placements, sources.callerMemberId)
    const policy = defaultRowOf(sources.defaults, budgetId)?.default
    const scope: RuleScope = {
      kind: "each",
      teams,
      count: people.length,
      includesYou: people.some((one) => one.isYou),
      isDefault: isDefaultWherePlaced(sources.defaults, budgetId, placements),
    }
    rules.push({
      id: `spend-each-${budgetId}`,
      name:
        policy?.name ??
        `${scope.isDefault ? "Each person added to" : "Per person in"} ${teams.join(", ")}, ${formatUsd(max)}`,
      type: "spend",
      scope,
      mode: "Enforce",
      subject: {
        userIds: people.flatMap((one) => (one.userId ? [one.userId] : [])),
      },
      spend: {
        max,
        caps: formatUsd(max),
        per: policy ? perWords(policy) : "",
        isEach: true,
      },
      people,
      teamDefault: defaultFor(
        sources.defaults,
        budgetId,
        (id) => teamName.get(id) ?? "A workspace",
      ),
    })
  }

  rules.push(...keyAccessRules(sources.keys, sources.now))
  return rules.sort((a, b) => a.name.localeCompare(b.name))
}

type RuleSortColumn = "name" | "limit" | "spent" | "used"

export interface RuleSort {
  column: RuleSortColumn
  direction: "ascending" | "descending"
}

/** Most used first for whoever sees spend; by name for anyone else. */
export function defaultRuleSort(isManager: boolean): RuleSort {
  return isManager
    ? { column: "used", direction: "descending" }
    : { column: "name", direction: "ascending" }
}

const SORT_VALUE: Record<
  Exclude<RuleSortColumn, "name">,
  (rule: Rule) => number | undefined
> = {
  limit: (rule) => rule.spend?.max ?? undefined,
  spent: (rule) => rule.spend?.spent,
  used: (rule) => rule.spend?.used,
}

/**
 * The list in a header's order. Rows with nothing in the column (an access or
 * data rule has no spend) follow the rest by name, whichever way it runs.
 */
export function sortRules(rules: readonly Rule[], sort: RuleSort): Rule[] {
  const sign = sort.direction === "ascending" ? 1 : -1
  const byName = (a: Rule, b: Rule) => a.name.localeCompare(b.name)
  if (sort.column === "name") {
    return [...rules].sort((a, b) => sign * byName(a, b))
  }
  const value = SORT_VALUE[sort.column]
  return [...rules].sort((a, b) => {
    const left = value(a)
    const right = value(b)
    if (left === undefined || right === undefined) {
      if (left === right) return byName(a, b)
      return left === undefined ? 1 : -1
    }
    return sign * (left - right) || byName(a, b)
  })
}

export type RuleAction =
  | "change-limit"
  | "remove-limit"
  | "change-default"
  | "stop-default"

/**
 * What the caller may do to a rule from its row, as the server allows it.
 * Owners and admins change or remove a limit the page can write, and change a
 * workspace's default. An owner or admin of a workspace who is only a member
 * of the organization may stop that workspace's default (production lets them
 * point it or delete it, never set an amount); nobody else gets a menu.
 */
export function ruleActions(
  rule: Rule,
  caller: {
    isManager: boolean
    canManageWorkspace: (workspaceId: string) => boolean
  },
): RuleAction[] {
  if (caller.isManager) {
    if (rule.spend?.target) return ["change-limit", "remove-limit"]
    return rule.teamDefault ? ["change-default"] : []
  }
  return rule.teamDefault?.workspaces.some((one) =>
    caller.canManageWorkspace(one.workspaceId),
  )
    ? ["stop-default"]
    : []
}

/** The default as the caller may stop it: their own workspace's, where several hand the budget out. */
export function stoppableDefault(
  teamDefault: TeamDefault,
  canManageWorkspace: (workspaceId: string) => boolean,
): TeamDefault {
  const own = teamDefault.workspaces.find((one) =>
    canManageWorkspace(one.workspaceId),
  )
  return own ? { ...teamDefault, ...own } : teamDefault
}

export type RuleColumn =
  | "name"
  | "scope"
  | "limit"
  | "spent"
  | "used"
  | "models"
  | "tools"
  | "actions"

/**
 * The columns a band shows this caller. Spent and Used only where the server
 * gives the spend; the actions lane wherever any row can have a menu. Content
 * moderation has a table of its own.
 */
export function ruleColumns(
  type: Exclude<RuleType, "data">,
  isManager: boolean,
  hasActions: boolean,
): RuleColumn[] {
  const actions: RuleColumn[] = hasActions ? ["actions"] : []
  if (type === "access") return ["name", "models", "tools", ...actions]
  const spend: RuleColumn[] = isManager ? ["spent", "used"] : []
  return ["name", "scope", "limit", ...spend, ...actions]
}

interface EmptyCopy {
  title: string
  body?: string
  /** The organization's Guardrails page, which the body's last word names. */
  link?: { label: string }
}

/** Whose API keys the caller reads, which an empty access band speaks for. */
interface KeyReader {
  /** The deployment's operator reads every key; anyone else, their own. */
  isDeploymentWide: boolean
  canCreateKey: boolean
  organizationName?: string
}

/** What an empty band says, by type and by who is reading it. */
export function emptyCopy(
  type: RuleType,
  isManager: boolean,
  keys: KeyReader = { isDeploymentWide: true, canCreateKey: true },
  workspaceName?: string,
): EmptyCopy {
  if (type === "access") {
    // An owner or admin also reads the organization's service keys.
    const whose = keys.isDeploymentWide
      ? "No API key has"
      : isManager
        ? `None of your API keys or ${keys.organizationName ?? "the organization"}’s service keys has`
        : "None of your API keys has"
    return {
      title: `${whose} a list of allowed models or tools.`,
      body: `A key without one can use every model and tool its workspace offers.${
        keys.canCreateKey
          ? " Pick them under More options when you create a key."
          : ""
      }`,
    }
  }
  if (type === "data") {
    return {
      title: `No content moderation runs in ${workspaceName ?? "this workspace"}.`,
      body: "It checks each request before it reaches a model. Set it up in the organization’s",
      link: { label: "Guardrails" },
    }
  }
  return isManager
    ? { title: "No budgets yet.", body: "Set one with New guardrail." }
    : { title: "No budget reaches your workspaces." }
}

/** What stopping a workspace's default leaves, said for its headcount. */
export function stopDefaultWords(count: number): string {
  const kept =
    count === 1
      ? "The 1 person under it keeps theirs."
      : `The ${count} people under it keep theirs.`
  return `${kept} A new amount is set by an owner or admin.`
}

const PEOPLE_SHOWN = 10

/**
 * The people a rule page lists: most spent first where the spend is shown,
 * otherwise by name, the first ten unless every one was asked for.
 */
export function peopleShown(
  people: readonly RulePerson[],
  isManager: boolean,
  isAll: boolean,
): RulePerson[] {
  const ordered = isManager
    ? [...people].sort(
        (a, b) =>
          (b.spent ?? 0) - (a.spent ?? 0) || a.name.localeCompare(b.name),
      )
    : [...people]
  return isAll ? ordered : ordered.slice(0, PEOPLE_SHOWN)
}

/** The people band's sentence, with the limits nobody holds any more counted rather than listed. */
export function peopleBandWords(formerCount: number): string {
  const base = "Each person has the whole limit to themselves."
  if (formerCount <= 0) return base
  return `${base} ${formerCount} ${
    formerCount === 1
      ? "limit held for someone no longer"
      : "limits held for people no longer"
  } in these workspaces ${formerCount === 1 ? "is" : "are"} not listed.`
}

/** "2 models, 1 tool"; a list that is not set allows any. */
export function accessWords(access: NonNullable<Rule["access"]>): string {
  const count = (list: string[] | null, one: string, many: string) =>
    list === null || list.includes("*")
      ? `any ${one}`
      : `${list.length} ${list.length === 1 ? one : many}`
  const words = `${count(access.models, "model", "models")}, ${count(access.tools, "tool", "tools")}`
  return words.charAt(0).toUpperCase() + words.slice(1)
}

/** One entry of an allow-list as a cell shows it. */
export interface ListEntry {
  /** The stored entry, or what stands for no list or an empty one. */
  id: string
  text: string
  /** A model or tool id, set in mono; words otherwise. */
  isId: boolean
}

/**
 * A key's model list: a provider wildcard in the words the model picker uses
 * for it, anything else as the id it is. No list allows every model.
 */
export function modelEntries(models: readonly string[] | null): ListEntry[] {
  if (models === null || models.includes("*")) {
    return [{ id: "*", text: "All models", isId: false }]
  }
  if (models.length === 0) return [{ id: "", text: "No models", isId: false }]
  return models.map((id) =>
    id.endsWith(":*")
      ? {
          id,
          text: `All ${providerDisplayName(id.slice(0, -2))} models`,
          isId: false,
        }
      : { id, text: id, isId: true },
  )
}

/** A key's search and fetch tools; no list, or the star, allows any. */
export function toolEntries(tools: readonly string[] | null): ListEntry[] {
  if (tools === null || tools.includes("*")) {
    return [{ id: "*", text: "Any tool", isId: false }]
  }
  if (tools.length === 0) return [{ id: "", text: "No tools", isId: false }]
  return tools.map((id) => ({ id, text: id, isId: true }))
}

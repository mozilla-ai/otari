import type { IconType } from "react-icons"
import { FiLayers, FiSliders, FiUser } from "react-icons/fi"

import { navItemForPath } from "./registry"
import type { NavItem, NavPath } from "./types"

/** A setting, field, column or button on a page. */
export interface SettingsItem {
  label: string
  /** The help beside it, or its config key: searched, and never shown. */
  about?: string
  /** A config key, which comes after what a page says in words. */
  isConfig?: boolean
}

/** One page the settings search can open. */
export interface SettingsEntry {
  id: string
  to: NavPath
  params?: { workspaceId: string }
  search?: { tab: string }
  label: string
  icon: IconType
  /** The rail's heading over it, since "General" is a row of two groups. */
  group: string
  /** The row it is nested under, when it has one. */
  parent?: string
  items: readonly SettingsItem[]
  /** False for a destination `TAB_CHANGED` has never named. */
  isRecorded: boolean
}

export interface SettingsResult {
  id: string
  entry: SettingsEntry
  label: string
  /** Where it is. */
  caption: string
  /** What to show on the page, when the result is not the page itself. */
  item?: SettingsItem
}

type Index = Readonly<
  Record<string, readonly (readonly [label: string, help?: string])[]>
>

/**
 * Every page the settings rail offers this caller, in the rail's order. Takes
 * rows the rail has already gated, so the search never names a hidden page.
 */
export function settingsEntries({
  index,
  config = [],
  workspaceId,
  organizationItems,
  deploymentItems,
  isVisible,
  isOperator,
  hasPasskeys,
}: {
  index: Index
  /** The running gateway's config, which only its API can list. */
  config?: readonly { key: string; description?: string | null }[]
  /** The selected workspace, when the rail offers its pages. */
  workspaceId: string | undefined
  organizationItems: readonly NavItem[]
  deploymentItems: readonly NavItem[]
  isVisible: (item: NavItem) => boolean
  /** Workspaces keep their budgets for a deployment operator. */
  isOperator: boolean
  hasPasskeys: boolean
}): SettingsEntry[] {
  /** What a page keeps from some callers, though its source names it. */
  const isOffered = (key: string, label: string) => {
    if (key === "/account") return hasPasskeys || !/passkey/i.test(label)
    // The list of workspaces shares a file with the budgets of one.
    if (
      key === "/workspaces" &&
      /^(budget|per-provider defaults)$/i.test(label)
    )
      return false
    if (key === "/workspaces" || key === "workspace:general")
      return isOperator || !/budget|per-provider defaults/i.test(label)
    return true
  }

  const itemsAt = (key: string): SettingsItem[] =>
    (index[key] ?? [])
      .filter(([label]) => isOffered(key, label))
      .map(([label, about]) => ({ label, about }))

  const fromItems = (group: string, items: readonly NavItem[]) =>
    items.filter(isVisible).flatMap((item): SettingsEntry[] => {
      const children = (item.children ?? []).filter((child) =>
        isVisible(navItemForPath(child.to) ?? item),
      )
      // One child left wears its parent's name on the rail, so it does here.
      const pages =
        children.length < 2
          ? [
              {
                to: (children[0] ?? item).to,
                label: item.label,
                icon: item.icon,
              },
            ]
          : children.map(({ to, label, icon }) => ({
              to,
              label,
              icon,
              parent: item.label,
            }))
      return pages.map((page) => ({
        ...page,
        id: page.to,
        group,
        items:
          page.to === "/settings"
            ? [
                ...itemsAt(page.to),
                ...config.map(({ key, description }) => ({
                  label: key,
                  about: description ?? undefined,
                  isConfig: true,
                })),
              ]
            : itemsAt(page.to),
        isRecorded: true,
      }))
    })

  const workspace = (
    tab: "general" | "providers",
    label: string,
    icon: IconType,
  ): SettingsEntry[] =>
    workspaceId === undefined
      ? []
      : [
          {
            id: `workspace:${tab}`,
            to: "/workspaces/$workspaceId",
            params: { workspaceId },
            search: tab === "general" ? undefined : { tab },
            label,
            icon,
            group: "Workspace",
            items: itemsAt(`workspace:${tab}`),
            isRecorded: false,
          },
        ]

  return [
    {
      id: "/account",
      to: "/account",
      label: "Account settings",
      icon: FiUser,
      group: "Account",
      items: itemsAt("/account"),
      isRecorded: false,
    },
    ...workspace("general", "General", FiSliders),
    ...workspace("providers", "Model & provider access", FiLayers),
    ...fromItems("Organization", organizationItems),
    ...fromItems("Deployment", deploymentItems),
  ]
}

/** What people call a thing when the page calls it something else. */
const SYNONYMS = [
  ["theme", "appearance", "light", "dark"],
  ["sso", "oidc", "saml", "okta", "single sign-on"],
  ["2fa", "mfa", "passkey", "webauthn"],
  ["pat", "access token"],
  ["photo", "picture", "avatar"],
  ["user", "member", "person", "teammate", "people"],
  ["dns", "domain", "email domains"],
  ["trace content", "session content"],
  ["zdr", "retention", "zero data retention"],
  ["residency", "gdpr", "region", "data location"],
  ["cap", "limit", "ceiling", "budget", "quota"],
  ["cost", "spend", "spending", "price", "pricing"],
  ["invoice", "receipt", "transaction", "billing"],
  ["smtp", "email delivery", "mail"],
  ["throttle", "rate limit", "rpm", "tpm"],
  ["vendor", "provider"],
  ["safety", "guardrail", "moderation"],
  ["uptime", "status", "health"],
  ["login", "signin", "sign-in", "sign in"],
  ["permission", "role"],
  ["add", "create", "new", "invite"],
  ["remove", "delete", "revoke"],
  ["edit", "change", "rename"],
]

function words(text: string): readonly string[] {
  return text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []
}

// Every keystroke reads the whole index, whose texts never change.
const wordsOf = new Map<string, readonly string[]>()

function indexedWords(text: string): readonly string[] {
  let found = wordsOf.get(text)
  if (!found) {
    found = words(text)
    wordsOf.set(text, found)
  }
  return found
}

/** "cache" and "caches", "address" and "addresses", "policy" and "policies". */
function isPlural(many: string, one: string): boolean {
  return (
    many === `${one}s` ||
    many === `${one}es` ||
    (one.endsWith("y") && many === `${one.slice(0, -1)}ies`)
  )
}

/** Whether every typed word begins a word of these texts, in any order. */
function matches(typed: readonly string[], ...texts: string[]): boolean {
  return typed.every((word) =>
    texts.some((text) =>
      indexedWords(text).some(
        (one) => one.startsWith(word) || isPlural(word, one),
      ),
    ),
  )
}

const MAX_PHRASINGS = 60

/** The query said each other way it could be, synonyms swapped in. */
function rephrased(typed: readonly string[]): (readonly string[])[] {
  const original = ` ${typed.join(" ")} `
  let phrasings = [original]
  for (const group of SYNONYMS) {
    const forms = group.flatMap((one) => {
      const form = words(one).join(" ")
      return [form, `${form}s`]
    })
    const said = forms.find((form) => original.includes(` ${form} `))
    if (!said) continue
    // Capped as it grows: each group multiplies it.
    phrasings = phrasings
      .flatMap((phrasing) => [
        phrasing,
        ...group.map((one) => phrasing.replace(` ${said} `, ` ${one} `)),
      ])
      .slice(0, MAX_PHRASINGS)
  }
  return [...new Set(phrasings)].slice(1).map(words)
}

const MAX_RESULTS = 30

/**
 * What a query finds, best first: pages by name, then what is on them by name,
 * by name and place together ("workspace budget"), and by help. A synonym
 * counts after all of those. Ties keep the rail's order, then the page's.
 */
export function searchSettings(
  query: string,
  entries: readonly SettingsEntry[],
): SettingsResult[] {
  const typed = words(query)
  if (typed.length === 0) return []
  const best = new Map<string, { rank: number; result: SettingsResult }>()

  const run = (typed: readonly string[], penalty: number) => {
    const start = typed.join(" ")
    const begins = (name: string) =>
      indexedWords(name).join(" ").startsWith(start)
    const keep = (rank: number, result: SettingsResult) => {
      const known = best.get(result.id)
      if (!known || rank + penalty < known.rank)
        best.set(result.id, { rank: rank + penalty, result })
    }
    for (const entry of entries) {
      const names = entry.parent ? [entry.label, entry.parent] : [entry.label]
      const place = [entry.group, ...names]
      const pageRank = names.some(begins)
        ? 0
        : matches(typed, ...names)
          ? 1
          : matches(typed, ...place)
            ? 3
            : undefined
      if (pageRank !== undefined)
        keep(pageRank, {
          id: entry.id,
          entry,
          label: entry.label,
          caption: entry.parent
            ? `${entry.group} · ${entry.parent}`
            : entry.group,
        })
      for (const item of entry.items) {
        // The page's own result says it already.
        if (item.label === entry.label) continue
        const about = item.about ?? ""
        const rank =
          begins(item.label) ||
          typed.every((word) => indexedWords(item.label).includes(word))
            ? 2
            : matches(typed, item.label)
              ? 3
              : pageRank === undefined && matches(typed, item.label, ...place)
                ? 4
                : pageRank === undefined && matches(typed, item.label, about)
                  ? 5
                  : undefined
        if (rank !== undefined)
          // A config key matched by its description alone comes last.
          keep(item.isConfig ? rank + (rank === 5 ? 6 : 2) : rank, {
            id: `${entry.id}#${item.label}`,
            entry,
            label: item.label,
            caption: `${entry.label} · ${entry.group}`,
            item,
          })
      }
    }
  }

  run(typed, 0)
  for (const other of rephrased(typed)) run(other, 6)
  return [...best.values()]
    .sort((a, b) => a.rank - b.rank)
    .slice(0, MAX_RESULTS)
    .map(({ result }) => result)
}

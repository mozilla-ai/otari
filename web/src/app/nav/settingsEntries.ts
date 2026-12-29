import type { IconType } from "react-icons"
import { FiLayers, FiSliders, FiUser } from "react-icons/fi"

import { navItemForPath } from "./registry"
import type { NavItem, NavPath } from "./types"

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
  holds?: readonly string[]
  /** False for a destination `TAB_CHANGED` has never named. */
  isRecorded: boolean
}

export interface SettingsResult {
  entry: SettingsEntry
  /** Where the page is, led by what on it matched when its name did not. */
  caption: string
}

const ACCOUNT_HOLDS = [
  "Your name",
  "Avatar",
  "Appearance",
  "Dashboard password",
  "Access tokens",
  "IP address",
  "Delete account",
]

/**
 * Every page the settings rail offers this caller, in the rail's order. Takes
 * rows the rail has already gated, so the search never names a hidden page.
 */
export function settingsEntries({
  workspaceId,
  organizationItems,
  deploymentItems,
  isVisible,
  hasPasskeys,
}: {
  /** The selected workspace, when the rail offers its pages. */
  workspaceId: string | undefined
  organizationItems: readonly NavItem[]
  deploymentItems: readonly NavItem[]
  isVisible: (item: NavItem) => boolean
  hasPasskeys: boolean
}): SettingsEntry[] {
  const fromItems = (group: string, items: readonly NavItem[]) =>
    items.filter(isVisible).flatMap((item): SettingsEntry[] => {
      const children = (item.children ?? []).filter((child) =>
        isVisible(navItemForPath(child.to) ?? item),
      )
      const base = { group, isRecorded: true }
      // One child left wears its parent's name on the rail, so it does here.
      if (children.length < 2) {
        const page = children[0] ?? item
        return [
          {
            ...base,
            id: page.to,
            to: page.to,
            label: item.label,
            icon: item.icon,
            holds: page.holds,
          },
        ]
      }
      return children.map((child) => ({
        ...base,
        id: child.to,
        to: child.to,
        label: child.label,
        icon: child.icon,
        parent: item.label,
        holds: child.holds,
      }))
    })

  const workspace = (
    tab: "general" | "providers",
    label: string,
    icon: IconType,
    holds: readonly string[],
  ): SettingsEntry[] =>
    workspaceId === undefined
      ? []
      : [
          {
            id: `workspace-${tab}`,
            to: "/workspaces/$workspaceId",
            params: { workspaceId },
            search: tab === "general" ? undefined : { tab },
            label,
            icon,
            group: "Workspace",
            holds,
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
      holds: hasPasskeys ? [...ACCOUNT_HOLDS, "Passkeys"] : ACCOUNT_HOLDS,
      isRecorded: false,
    },
    ...workspace("general", "General", FiSliders, [
      "Name",
      "Description",
      "Default member budget",
      "Keep what agent sessions were about",
    ]),
    ...workspace("providers", "Model & provider access", FiLayers, [
      "Restriction mode",
      "Blocked providers",
      "Blocked model makers",
      "Require zero data retention",
      "Allowed data locations",
    ]),
    ...fromItems("Organization", organizationItems),
    ...fromItems("Deployment", deploymentItems),
  ]
}

function words(text: string): string[] {
  return text.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []
}

/** Whether every typed word begins a word of the text, in any order. */
function matches(typed: readonly string[], text: string): boolean {
  const found = words(text)
  return typed.every((word) => found.some((one) => one.startsWith(word)))
}

/**
 * The pages a query finds, best first: by name, then by group ("organization
 * general"), then by something the page holds. Ties keep the rail's order.
 */
export function searchSettings(
  query: string,
  entries: readonly SettingsEntry[],
): SettingsResult[] {
  const typed = words(query)
  if (typed.length === 0) return []
  return entries
    .flatMap((entry): { rank: number; result: SettingsResult }[] => {
      const place = entry.parent
        ? `${entry.group} · ${entry.parent}`
        : entry.group
      const found = (rank: number, held?: string) => [
        {
          rank,
          result: { entry, caption: held ? `${held} · ${place}` : place },
        },
      ]
      const names = entry.parent ? [entry.label, entry.parent] : [entry.label]
      const start = typed.join(" ")
      if (names.some((name) => words(name).join(" ").startsWith(start))) {
        return found(0)
      }
      if (matches(typed, names.join(" "))) return found(1)
      if (matches(typed, `${names.join(" ")} ${entry.group}`)) return found(2)
      const held = entry.holds?.find((one) =>
        matches(typed, `${one} ${names.join(" ")} ${entry.group}`),
      )
      return held ? found(3, held) : []
    })
    .sort((a, b) => a.rank - b.rank)
    .map(({ result }) => result)
}

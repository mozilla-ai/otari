import { Button, Popover } from "@heroui/react"
import { Link, type LinkProps } from "@tanstack/react-router"
import type { ReactNode } from "react"
import { useState } from "react"
import type { IconType } from "react-icons"
import { FaDiscord } from "react-icons/fa"
import {
  FiBookOpen,
  FiChevronDown,
  FiChevronRight,
  FiFileText,
  FiLogOut,
  FiMessageCircle,
  FiSettings,
  FiShield,
} from "react-icons/fi"
import type { SettingsTarget } from "@/app/nav/navigationHistory"
import {
  AccountBadge,
  useAccountBadgeLabel,
} from "@/app/nav/overlayAccountBadge"
import { PLAYGROUND_NAV_ITEM } from "@/app/nav/registry"
import { useNavVisibility } from "@/app/nav/useNavVisibility"
import type { OrganizationContext } from "@/client"
import { useAuth } from "@/features/auth/AuthContext"
import { useSessionCaller } from "@/shared/api/auth"
import { OTARI_COMMUNITY_URL } from "@/shared/helpers/community"
import { documentationHref } from "@/shared/helpers/docs"
import { useDeployment } from "@/shared/hooks/useDeployment"
import {
  NAV_ICON_CLASS,
  NAV_TRANSITION,
  navIndicatorClass,
  navRowClass,
} from "./rowStyles"

// 36px rows at 13.5px, which is the menu's own scale rather than the rail's,
// because a menu row is read once on the way to a decision rather than scanned
// as a standing list.
//
// That 36px is a desk figure. This menu also renders inside the mobile drawer,
// where these rows are tapped, so below `md` they take the 44px touch floor and
// the menu's own scale resumes at the breakpoint.
const MENU_ROW = `flex min-h-11 w-full items-center gap-2.5 rounded-md px-2.5 text-left text-shell-label font-medium md:min-h-9 ${NAV_TRANSITION}`
const MENU_ROW_RESTING = "text-foreground hover:bg-surface-alt"
const MENU_ROW_DISABLED = "cursor-not-allowed text-muted opacity-60"
// No vertical margin: the dialog's own 6px gap is the menu's rhythm, and a
// divider that adds to it sits in a wider gutter than the design draws.
// The menu's glyphs are the marks `otari-ai/frontend/src/app/nav/accountDestinations.ts`
// names for the same rows, at the rail's own 16px and muted against the label.
const MENU_ICON_CLASS = `${NAV_ICON_CLASS} text-muted`
const MENU_DIVIDER = "h-px shrink-0 bg-border"

function sessionIdentity(caller: OrganizationContext["caller"]): {
  name: string
} {
  return {
    name: caller?.full_name?.trim() || caller?.email?.trim() || "Signed in",
  }
}

function MenuItem({
  label,
  icon: Icon,
  onPress,
  isDisabled,
  title,
  trailingIcon,
  className = "",
}: {
  label: string
  /** A Feather mark, named at the call site and dressed here. */
  icon: IconType
  onPress?: () => void
  isDisabled?: boolean
  title?: string
  trailingIcon?: ReactNode
  className?: string
}) {
  return (
    <button
      type="button"
      disabled={isDisabled}
      title={title}
      // A disabled button takes no focus, so the tooltip is pointer-only. Fold
      // the reason into the name instead, which a screen reader still reads
      // when browsing past the item.
      aria-label={isDisabled && title ? `${label} (${title})` : undefined}
      onClick={onPress}
      className={`${MENU_ROW} ${isDisabled ? MENU_ROW_DISABLED : MENU_ROW_RESTING} ${className}`}
    >
      <Icon aria-hidden="true" className={MENU_ICON_CLASS} />
      <span className="min-w-0 flex-1 truncate">{label}</span>
      {/* The trailing lane is held open on every row, so labels share a column. */}
      {trailingIcon ? (
        <span className="flex w-11 shrink-0 justify-end">{trailingIcon}</span>
      ) : (
        <span aria-hidden="true" className="h-0 w-11 shrink-0" />
      )}
    </button>
  )
}

/**
 * A row that goes to a route in this app.
 *
 * A router `Link`, not `MenuExternalLink`: an `<a href>` to a route would
 * reload the whole shell. It closes the menu on the way, since the popover
 * outlives a client-side navigation that leaves it open over the new page.
 */
function MenuLink({
  label,
  icon: Icon,
  to,
  params,
  search,
  onNavigate,
  className = "",
  trailing,
}: {
  label: string
  icon: IconType
  /** Typed off `Link` itself, so the route tree is what validates it. */
  to: LinkProps["to"]
  params?: LinkProps["params"]
  search?: LinkProps["search"]
  onNavigate: () => void
  className?: string
  /** Fills the lane the spacer otherwise holds open, so nothing moves. */
  trailing?: ReactNode
}) {
  return (
    <Link
      to={to}
      params={params}
      search={search}
      onClick={onNavigate}
      className={`${MENU_ROW} ${MENU_ROW_RESTING} ${className}`}
    >
      <Icon aria-hidden="true" className={MENU_ICON_CLASS} />
      <span className="min-w-0 flex-1 truncate">{label}</span>
      {trailing ? (
        <span className="flex w-11 shrink-0 justify-end">{trailing}</span>
      ) : (
        <span aria-hidden="true" className="h-0 w-11 shrink-0" />
      )}
    </Link>
  )
}

function MenuExternalLink({
  label,
  icon: Icon,
  href,
  className = "",
}: {
  label: string
  icon: IconType
  href: string
  className?: string
}) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className={`${MENU_ROW} ${MENU_ROW_RESTING} ${className}`}
    >
      <Icon aria-hidden="true" className={MENU_ICON_CLASS} />
      <span className="min-w-0 flex-1 truncate">{label}</span>
      <span aria-hidden="true" className="h-0 w-11 shrink-0" />
    </a>
  )
}

export function AccountMenu({
  isCollapsed,
  settingsTarget,
  triggerRef,
  onOpenSettingsLevel,
  onSettingsNavigate,
  onOpenFeedback,
}: {
  isCollapsed: boolean
  /** Where the Settings row goes, resolved by the shell, which owns the memory. */
  settingsTarget: SettingsTarget
  /** So the shell can return focus here when a level it opened closes. */
  triggerRef?: React.RefObject<HTMLButtonElement | null>
  /**
   * Below `md`, what the Settings row does instead of navigating: the rail opens
   * as a level inside the drawer, and this popover has closed by then.
   */
  onOpenSettingsLevel?: () => void
  /** Called when the Settings row navigates. */
  onSettingsNavigate?: () => void
  /**
   * Below `md`, opens the Contact dialog, which the shell mounts outside this
   * popover. From `md` up the top bar carries it beside Docs.
   */
  onOpenFeedback?: () => void
}) {
  const { logout } = useAuth()
  const { docs_url, terms_url, privacy_url, feedback_enabled } = useDeployment()
  const isNavVisible = useNavVisibility()
  const [open, setOpen] = useState(false)
  const identity = sessionIdentity(useSessionCaller())
  const badgeLabel = useAccountBadgeLabel()
  const triggerLabel = badgeLabel
    ? `Account: ${identity.name}, ${badgeLabel}`
    : `Account: ${identity.name}`

  return (
    <Popover isOpen={open} onOpenChange={setOpen}>
      {/* HeroUI's Button, not a plain one: the popover wires its trigger through
          react-aria, and a bare <button> leaves it unopenable. It fills the
          band it closes the rail with, so the hover fill is the band rather
          than a pill sitting inside it. */}
      <Button
        ref={triggerRef}
        variant="ghost"
        // The identity this control exists to draw, folded into the name: a
        // static `aria-label` wins over the children, so a screen reader
        // otherwise hears "Account" and never who is signed in. On the
        // collapsed rail the name is not rendered at all, so this is the only
        // place it could reach anybody there. What the badge shows follows the
        // name when a build gives it words of its own.
        aria-label={triggerLabel}
        // `expandedJustify` rather than a `justify-start` appended here: this is
        // a HeroUI `Button`, which arrives centered, and the collapsed rail
        // wants the monogram in the icon column instead.
        className={navRowClass({
          isCollapsed,
          isBand: true,
          expandedJustify: "start",
        })}
      >
        <AccountBadge />
        {isCollapsed ? null : (
          <>
            <span className="min-w-0 flex-1 truncate text-left text-foreground">
              {identity.name}
            </span>
            <FiChevronDown
              aria-hidden="true"
              className={`text-muted ${navIndicatorClass({ open })}`}
            />
          </>
        )}
      </Button>
      {/* Opens upward: the control is pinned to the bottom of the rail. */}
      <Popover.Content placement="top start">
        {/* Named, like the collapsed nav flyout and the switcher's create modal:
            a dialog with no accessible name is announced as an unnamed one, and
            the trigger's own name does not carry over to it. */}
        <Popover.Dialog
          aria-label="Account"
          className="flex w-[17rem] flex-col gap-1.5"
        >
          {onOpenSettingsLevel ? (
            // A button, not a link: the page behind the drawer has not moved.
            <MenuItem
              label="Settings"
              icon={FiSettings}
              trailingIcon={
                <FiChevronRight
                  aria-hidden="true"
                  className={MENU_ICON_CLASS}
                />
              }
              onPress={() => {
                setOpen(false)
                onOpenSettingsLevel()
              }}
            />
          ) : (
            <MenuLink
              label="Settings"
              icon={FiSettings}
              {...settingsTarget}
              onNavigate={() => {
                setOpen(false)
                onSettingsNavigate?.()
              }}
              trailing={
                <FiChevronRight
                  aria-hidden="true"
                  className={MENU_ICON_CLASS}
                />
              }
            />
          )}
          <div className={MENU_DIVIDER} />
          {/* The top bar's destinations remain reachable in the mobile drawer. */}
          {isNavVisible(PLAYGROUND_NAV_ITEM) && (
            <MenuLink
              label={PLAYGROUND_NAV_ITEM.label}
              icon={PLAYGROUND_NAV_ITEM.icon}
              to={PLAYGROUND_NAV_ITEM.to}
              onNavigate={() => setOpen(false)}
              className="md:hidden"
            />
          )}
          <MenuExternalLink
            label="Docs"
            icon={FiBookOpen}
            href={documentationHref({ docs_url })}
            className="md:hidden"
          />
          {feedback_enabled && onOpenFeedback ? (
            <MenuItem
              label="Contact"
              icon={FiMessageCircle}
              className="md:hidden"
              onPress={() => {
                setOpen(false)
                onOpenFeedback()
              }}
            />
          ) : null}
          <MenuExternalLink
            label="Community"
            icon={FaDiscord}
            href={OTARI_COMMUNITY_URL}
            className="md:hidden"
          />
          {terms_url ? (
            <MenuExternalLink
              label="Terms of service"
              icon={FiFileText}
              href={terms_url}
            />
          ) : null}
          {privacy_url ? (
            <MenuExternalLink
              label="Data & Privacy"
              icon={FiShield}
              href={privacy_url}
            />
          ) : (
            <MenuItem
              label="Data & Privacy"
              icon={FiShield}
              title="The gateway stores its data locally and reports nothing outward, so there is nothing to configure here yet."
              isDisabled
            />
          )}
          <div className={MENU_DIVIDER} />
          {/* Neutral, not danger-colored. Ending a session is reversible by
              signing in again, so red here spends the color that marks the
              deletes on the pages behind this menu. */}
          <MenuItem
            label="Log out"
            icon={FiLogOut}
            onPress={() => void logout()}
          />
        </Popover.Dialog>
      </Popover.Content>
    </Popover>
  )
}

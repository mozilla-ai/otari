/**
 * Renders nothing here; an overlay that holds a wallet replaces this module at
 * build time. Its alias key is `@/app/nav/overlayWalletSlot`: an
 * `OVERLAY_MODULE_OVERRIDES` entry keyed on `@/app/overlayWalletSlot` matches
 * nothing. The slot inherits the top bar's `hidden md:flex`, so a chip is
 * desktop-only.
 */
export function WalletNavSlot() {
  return null
}

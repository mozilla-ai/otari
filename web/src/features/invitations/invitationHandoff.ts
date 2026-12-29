/**
 * The invitation token, kept across the sign-in or sign-up the accept page
 * sends a visitor through.
 *
 * Accepting an invitation needs a session, because a token says which
 * invitation is being answered and cannot say who is joining. A visitor with no
 * session therefore leaves the accept page to get one and comes back, and the
 * token has to outlive that trip.
 *
 * It cannot travel in the URL that trip takes. The accept link carries its
 * token in a fragment, which a browser never sends to a server; a path and
 * query are sent on every full load, and are what an access log keeps. So the
 * token is kept in this browser instead.
 *
 * `sessionStorage`, so it dies with the tab rather than steering a later visit.
 * Every door out of the accept page comes back to the same tab: a sign-in and a
 * provider round trip both return to it, and a sign-up carrying this token is
 * verified at once and sends no mail, so nothing opens in a second one.
 */

const STORAGE_KEY = "otari.dashboard.invitationToken"

/**
 * Keep this token for the trip, replacing whatever an earlier link left.
 *
 * An empty token keeps nothing and clears what was there, so a malformed link
 * cannot leave an older invitation standing in for the one it names.
 */
export function rememberInvitationToken(token: string): void {
  try {
    if (token === "") {
      window.sessionStorage.removeItem(STORAGE_KEY)
      return
    }
    window.sessionStorage.setItem(STORAGE_KEY, token)
  } catch {
    // Storage off: the visitor opens their link again once they have a session.
  }
}

/**
 * The token kept for the trip, or "" when there is none.
 *
 * Read without clearing, because two pages read it: sign-up proves the address
 * with it, and the accept page accepts with it once the session arrives.
 */
export function readInvitationToken(): string {
  try {
    return window.sessionStorage.getItem(STORAGE_KEY) ?? ""
  } catch {
    return ""
  }
}

/** Drop the kept token, once the invitation it names has been answered. */
export function forgetInvitationToken(): void {
  try {
    window.sessionStorage.removeItem(STORAGE_KEY)
  } catch {
    // Nothing was kept.
  }
}

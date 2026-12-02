/**
 * Where a build that has a first-request guide of its own mounts it.
 *
 * The seam `features/overview/OverviewPage.tsx` mounts over Home and Sessions,
 * and the module a superset build replaces by alias, under this name and with
 * these props. The base default renders nothing: this gateway's first request
 * is the full page (`features/firstRun/`), mounted in front of the dashboard by
 * the post-sign-in gate, so nobody is shown a sheet over it.
 *
 * Whatever the replacement imports from this directory (`ListeningPanel`,
 * `SetupSuccessMark`, `setupFailureCopy`, `setupSnippets`, `setupTransition`) is
 * part of that contract and stays, whether or not the base uses it.
 */
export function SetupGuide(_props: {
  /**
   * Whether a request from this caller could succeed: the page's answer to
   * give, since only it knows what that caller may call.
   */
  canServeRequests: boolean
}) {
  return null
}

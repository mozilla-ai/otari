/**
 * What each settings page holds, by its address: `[label, help?]`.
 *
 * Empty as written. The `settingsIndex` plugin (`web/settingsIndex.ts`) puts
 * the pages' own words here when the dashboard is built.
 */
export const SETTINGS_INDEX: Readonly<
  Record<string, readonly (readonly [label: string, help?: string])[]>
> = {}

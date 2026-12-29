# The rail

The left rail. Never hand-write a row: `rowStyles.ts` owns the classes, and a page adds its route to
`src/app/nav/registry.ts`:

```text
Who is the page for?
 ├── Whoever runs this deployment      -> `DEPLOYMENT_SECTIONS`
 ├── An organization's owner or admin  -> `ORGANIZATION_NAV_SECTIONS`. Name its `surface`
 ├── Anyone working in the workspace   -> `BASE_NAV_SECTIONS`
 └── It is one record of a listed page -> no row. The list's row stays selected
```

`surface` hides the row where the deployment does not serve that API. Without it, the row opens a page that fails.

One row shell, four states. The 2px left border is **always present** and
transparent when unselected, so a selection adds no width and nothing shifts.

| State | Treatment |
| --- | --- |
| Resting | `text-muted`, transparent border |
| Hover | `surface-alt` fill, ink to full. Two channels, so it reads on touch |
| Selected | `surface-subtle` plus a 2px `border-foreground`. The one 2px rule in the product |
| Ancestor | Full ink, no fill: the open parent of the selected child |

Every row is `min-h-8` (32px) with a pointer and `min-h-11` (44px) on touch, set
as a minimum rather than as vertical padding, so a two-line label grows the row
instead of breaking the touch floor. Labels are 13px (`text-shell-label`) and the
glyph sits 8px from its label.

Expanded rail is `15rem`, collapsed is `4.5rem` with icons centered in the same
row and labels in a tooltip. The states are the same values; only the label goes.

The selected row is announced as current (`aria-current="page"`), on a detail
page too. A destination with no row of its own selects the row that stands for
it: the workspace roster selects People (`railPathForPath`). The workspace's
content moderation is a band of Guardrails (`/guardrails`), not a page of its
own, so nothing else needs a stand-in row.

The workspace rail opens with its one action, **Create API key**, a 32px primary
button above the rows for anyone who may create a key; collapsed, it is a "+"
named by a tooltip. Its foot carries the team budget for an organization owner
or admin once a limit exists: spent, of how much, and a meter.

The rail ends in the account band and holds no other footer row. The account
menu above it carries one **Settings** row (a gear) for everyone. It goes to the
last settings page visited, Account the first time, and swaps to the settings
rail. In the phone drawer, from the workspace rail, it opens that rail as a level
inside the drawer, and Back returns focus to the account control. The row stays
reachable with the rail collapsed, because the control that opens the menu does.

## The settings rail

One rail for every settings page, `/account` included, under the "Back to
{workspace}" band. Its groups, in order, each drawn only when the caller has a
row in it:

- **Account**: Account settings.
- **Workspace**, with the selected workspace's name at the right of the heading:
  General, and Model & provider access. For its owner or admin, or the
  organization's. Any other workspace, opened from the Workspaces
  list, keeps its tabs and lights Workspaces.
- **Organization**: the organization registry's sections under one heading.
- **Deployment**: the deployment registry, shut until its heading is opened and
  open on one of its own pages. Collapsed, the heading is an icon.

A search field leads the rail, focused by `/` on any settings page. While something is typed, the results stand
where the groups were: a page or a setting on one, and under it where it is. It finds only pages the caller has.
Opening a setting scrolls to it and outlines it for a moment; one in a dialog opens its page. Escape clears the
search. Collapsed, it is an icon that opens the rail.

The index writes itself when the dashboard is built (`web/settingsIndex.ts`), from each page's headings, labels,
help, buttons and columns. Write those as plain text, or a constant in the same file: words put together at run
time are not found. A word people use that no page says goes in `SYNONYMS` in `settingsEntries.ts`.

## Section headings in the rail

`NAV_SECTION_HEADING_CLASS`, which is the `text-overline` role.

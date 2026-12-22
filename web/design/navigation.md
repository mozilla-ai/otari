# Navigation and selection

Three ways to switch, and they are not interchangeable.

```text
Does the choice change what the page shows, as a sibling surface?
 └── TabRow            (Overview / Members / Domains)
Is it a closed set of alternatives to one value?
 └── Segmented         (24h / 7d / 30d / 90d)
Does it narrow a list that is already on screen?
 └── FilterChips + FilterSelect / FilterMultiComboBox
Does it change route?
 └── A rail row, from the nav registry. Never a Tab.
```

## Signatures

```ts
Tab: { isActive, onPress, children }
TabRow: { children }
Segmented: { label, value, size?: "sm" | "md", onChange: (next: string) => void,
  options: { value, label }[] }
FilterChips: { chips: FilterChip[], children, onClearAll?, start?, end? }
FilterChip: { key, label, value, clearLabel?, onClear: () => void }
DismissChip: { value, onDismiss, label?, dismissLabel? }
```

`FilterChips` goes **inside** `Toolbar`, and it renders the selects (`children`) and
the chips they produce together, so a page places one component and not two. `start`
and `end` are slots on the control row for things that are not filters: a search
field at the start, a `RefreshButton` at the end.

`onClearAll` is the caller's to pass or omit; the component does not count for you.
Omit it below two chips.

A `FilterChip` splits the dimension (`label`, "Provider") from the current value
(`value`, "OpenAI") so the chip can print them at two weights, and its handler is
`onClear`, not `onRemove`. `FilterChips`'s `children` are the selects themselves: it
renders the controls and the chips together, so a page does not place both.

## TabRow

No track and no underline: the selected fill (`surface-subtle`) is the whole
signal. Deliberately not `role="tablist"`, because these do not promise the
roving-focus contract a tablist implies; they are buttons in a row.

A row that runs past its column scrolls rather than wraps, and fades out on the
edge that has more beyond it, so a tab cut at the screen's edge reads as more to
reach rather than as a rendering fault.

The exception is `TabRow wraps`, for the few answers to one question (a key's
model access: inherit, only selected, block all). There an answer hidden past the
edge reads as no answer, so whole tabs wrap onto another line instead. A label
still never wraps.

A tab is 44px tall below `md`, the touch floor; the desktop height is unchanged.

A tab's parts are spaced on screen by the tab's own `gap`, because a flex row does not
render a whitespace-only text node between two children. A label with a count beside
it still keeps a real text space between the two children (`{" "}`), so the text
content and the accessible name read `Gates · 1 blocked` and not `Gates· 1 blocked`.

## Segmented

The track is what says "these are the alternatives and there are no others". Native
radios underneath, so the semantics come free. Four options or fewer; past that use
a `FilterSelect`.

Use `size="md"` beside 36px buttons; the default `sm` matches 32px controls.
Both sizes keep 44px label targets on mobile.

```tsx
// Correct
<Segmented
  label="Time range"
  value={range}
  onChange={setRange}
  options={[
    { value: "24h", label: "24h" },
    { value: "7d", label: "7d" },
    { value: "30d", label: "30d" },
  ]}
/>

// Incorrect: a switcher with no track reads as tabs, and this one does not
// change what the page is, only one of its values
<TabRow>{ranges.map((r) => <Tab key={r} isActive={r === range} onPress={…}>{r}</Tab>)}</TabRow>
```

## FilterChips

Each chip is removable and states its own dimension (`Provider: OpenAI`), so a
reader can tell why a list is short without opening a menu. `onClearAll` appears
once there are two. `DismissChip` is the single chip on its own.

## The rail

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

Never hand-write a nav row. `rowStyles.ts` owns the classes and
`rowStyles.test.ts` asserts them; a page adds a route to the registry instead.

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
  organization's. These replace the tabs on that workspace's page; any other
  workspace, opened from the Workspaces list, keeps its tabs and lights
  Workspaces.
- **Organization**: the organization registry's sections under one heading.
- **Deployment**: the deployment registry, shut until its heading is opened and
  open on one of its own pages. Collapsed, the heading is an icon.

## Section headings in the rail

`NAV_SECTION_HEADING_CLASS`, which is the `text-overline` role. A rail section
heading is a label above a group, which is exactly what that role is for.

# Otari dashboard design system

One flat plane, divided by hairlines. No cards, no rounded corners, no shadow, and one teal
accent spent once per band. An operator opens this dashboard to learn what it is costing them
and what is broken, so every element either answers that or is removed.

You do not design here. You pick a recipe, fill it with shared components, and cut until
only the answer is left.

## Four steps, every time

1. **Copy a page.** Open [recipes.md](recipes.md), take the recipe that matches, and open the real
   page it names. When the request is a change to an existing page, keep that page's structure
   and change only what was asked: an ask for one thing is not an invitation to redesign.
2. **Decide what goes on it.** Read [composition.md](composition.md). Most bad screens here are built
   from the right components and say too much.
3. **Read the topic file** for each component you place, from the table below.
4. **Look at it.** Run the page and open the pictures: [check.md](check.md). A screen nobody has
   looked at is not finished, whatever the tests say.

## The layer rule

Components read **semantic tokens only**. Never a raw value, never a primitive.

| Write | Never write | Why |
| --- | --- | --- |
| `bg-surface`, `text-muted`, `border-border` | `bg-[#ffffff]`, `bg-white`, `text-gray-500` | There are two themes, and a raw value follows neither |
| `text-caption`, `text-overline` | `text-[13px]`, `text-xs font-semibold uppercase` | A size spelled inline belongs to no scale |
| `variant="ghost"` | `variant="outline"`, `variant="secondary"` | Three variants exist. A fourth renders unstyled |

`src/styles/foundation.test.ts` fails the build on all three.

Four values are set once, for everything. Never restate them:

- **Radius is 0.** Never `rounded-*`.
- **Elevation is none.** Never `shadow-*`. Divide with a line, and let a component draw it.
- **Emphasis is weight 550**, from a type role. Never `font-bold`, and never `font-medium`, which is 400 here
  and does nothing.
- **Disabled is `opacity: 0.4`.** Use `isDisabled`, never a class.

## Topics

| File | Read it when you place |
| --- | --- |
| [recipes.md](recipes.md) | A whole page: table, settings, detail, create dialog |
| [composition.md](composition.md) | Anything. What earns a place, what to cut, words, missing and long values |
| [check.md](check.md) | The last step: how to see your page, and what to look for |
| [layout.md](layout.md) | `PageStack`, `PageIntro`, `Section`, `Band`, `Toolbar`, `SettingsGroup`, side panels |
| [lines.md](lines.md) | A border, a gap or padding. The answer is nearly always "do not" |
| [data.md](data.md) | `DataTable`, `TablePagination`, `BulkActionBar` |
| [indicators.md](indicators.md) | A status, a tag, a badge: `Dot`, `Chip`, `Badge`, `SeverityMark` |
| [metrics.md](metrics.md) | `KpiStrip`, `TrendChip`, `SpendMeter`, charts |
| [actions.md](actions.md) | `Button`, `IconButton`, a create action, copy, refresh |
| [row-actions.md](row-actions.md) | `RowActionRow`, a delete, a confirmation |
| [forms.md](forms.md) | `Field`, `Select`, `Toggle`, validation, field height |
| [pickers.md](pickers.md) | `ComboBoxField`, `MultiSelect` |
| [dialogs.md](dialogs.md) | `FormDialog`, `ConfirmDialog`, `Dialog` |
| [feedback.md](feedback.md) | Errors, notes, empty, loading, `Toast` |
| [navigation.md](navigation.md) | `TabRow`, `Segmented`, `FilterChips`, disclosures |
| [rail.md](rail.md) | The left rail and its rows |
| [overlays.md](overlays.md) | `Tooltip`, `Popover` |
| [typography.md](typography.md), [colors.md](colors.md) | Text or color of your own |
| [motion-and-access.md](motion-and-access.md) | A transition, an icon-only control, a phone layout |

## Where things come from

- A component lives at `@/design-system/<topic>/<Component>`: `@/design-system/data/DataTable`.
  There is no barrel, and every export is named. Import `Button` from
  `@/design-system/actions/Button`, never from `@heroui/react`.
- Six live in a neighbor's file: `CopyableValue` in `actions/CopyField`, `RowActionRow` in `actions/RowAction`,
  `Tab` in `navigation/TabRow`, `SettingsBlock` in `layout/SettingsGroup`, `DialogSection` in `feedback/Dialog`,
  and every chart in `metrics/charts`.
- `@/shared/components/` holds what knows about the app: `Band`, `BackLink`, `ViewTabs`, `PeekPanel`.
- **Never format a value by hand.** `@/shared/helpers/format` has `formatUsd`, `formatNumber`,
  `formatTokens`, `formatPct`, `formatDate`, `formatDateTime` and `formatRelative`.
  `toLocaleString()` at a call site is how two pages print one number two ways.
- Icons come from `react-icons/fi`, `size-4`, always `aria-hidden`.
- **Never write `useMemo`, `useCallback` or `memo`.** The React Compiler does it.
- **A component's props are its types.** Open the file: these docs say when, not every prop.
- Never import from `@/shared/components/deprecated/`, and never use HeroUI's `Card`: each puts a
  box back on a flat page. The replacements are `KpiStrip`, `SettingsGroup` and `Section`.
- Data comes from the hooks in `src/shared/api/`, never a raw `fetch`. Filters and page state live in
  the address, through `src/shared/helpers/urlState.ts`.

## The extraction contract

`src/design-system/` may import nothing else under `src/`. A component that needs the API, the router
or a domain type goes in `src/shared/components/`. The reasons, and how to add a component, are in
[src/design-system/README.md](../src/design-system/README.md).

# Layout

A page is a stack of parts. The parts own their lines, gaps and padding, and a page writes none of
them. Where lines go is in [lines.md](lines.md). Whole pages are in [recipes.md](recipes.md).

## Which part?

```text
Is it the opening of the page?            -> PageIntro, first, always
Is it a group with a heading?             -> Band. It writes the heading for you
Is it a group with no heading?            -> Section
Is it search and filters over a list?     -> Toolbar
Is it records?
 ├── Several attributes each              -> DataTable
 └── One or two lines each                -> Collection, each row an `otari-gutter`
Is it settings?                           -> SettingsGroup of SettingRow
Is it one record, read beside its list?   -> PeekPanel
```

`PageStack` holds a page's parts. A page returns one, or a fragment. **Never a column with a `gap-*`
between parts**: the gap opens between a line and the text it belongs to.

## PageIntro

`title`, and at most one `action`. It renders the page's `h1`, so never write one.

`detail` is one line of the record's own facts, on a detail page. Never what the page is for.

```tsx
// Correct
<PageIntro title="API keys" action={<Button variant="primary" onPress={openCreate}>Create API key</Button>} />
<PageIntro title={person.name} detail={`${roleLabel} · ${person.email}`} />

// Incorrect: a sentence everyone reads once and scrolls past forever
<PageIntro title="API keys" detail="Create and manage the keys your applications use." />
```

## Band and Section

`Band` (`@/shared/components/Band`) is a `Section` with a heading row: `title`, `count`, `action`. Use it
for every titled group. `Section` is the same region with no heading.

```tsx
// Correct
<Band title="People" count={people.length} action={<Button onPress={add}>Add people</Button>}>
  <DataTable … />
</Band>

// Incorrect: a hand-drawn heading, a hand-drawn line and a card
<div className="border-t border-border pt-5"><h3 className="text-lg font-bold">People</h3>…</div>
```

A page with one collection has no `Band`: `PageIntro` already names it. A heading that repeats the page's
title says one thing twice.

## Toolbar

One row above a list: search first, then filters, then refresh. Filters go inside `FilterChips`
([navigation.md](navigation.md)). It already carries `.otari-toolbar`. `className` is for layout only.

## SettingsGroup and SettingRow

Each direct child of a `SettingsGroup` is one row, and the group draws the line between them. A child
that is not a `SettingRow` goes in a `SettingsBlock`, which puts it on the gutter.

```tsx
// Correct
<SettingsGroup title="Access">
  <SettingRow label="Allow passkeys" control={<Toggle label="Allow passkeys" … />} />
  <SettingRow label="Session length" control={<Select label="Session length" … />} />
  <SettingsBlock><Button variant="primary" onPress={save}>Save access</Button></SettingsBlock>
</SettingsGroup>

// Incorrect: one child, so it is one row, with lines drawn by hand
<SettingsGroup title="Access">
  <div className="divide-y divide-border-subtle">…</div>
</SettingsGroup>
```

- **Controls share one lane, and a control fills it.** Never set a control's width in a row: a URL, a
  select and a number sized apart give the column three left edges.
- `isNested` indents a row that belongs to the one above it.
- `isBounded` frames the group and makes its fields 32px. Use it on a page of several small groups.
- `action` holds what the group is added to with, on its heading row.
- `configKey` prints the config name a setting writes, for a deployment operator.
- `docsHref` adds a link to the manual after the description. Use it in place of a paragraph.

## PeekPanel

`@/shared/components/PeekPanel`: one record, over the right half of its list, resizable, with next and
previous. `features/traces/TracePeek.tsx` and `features/activity/RequestPeek.tsx` use it.

```text
Is reading the record most of the work?
 ├── Yes, and people compare several in a row -> PeekPanel
 ├── Yes, and it has a name people link to    -> its own detail page
 └── No, it is 2 or 3 more facts              -> DataTable's renderDetail
```

`SidePanel` and `ListDetail` are in the design system and no page uses them. Use `PeekPanel`.

## Spacing

Every gap is a multiple of 4px. Between parts it belongs to the components. Inside a part:

| Between | Class |
| --- | --- |
| An icon and its word | `gap-2` |
| A value and its caption | `gap-0.5` or `gap-1` |
| Buttons in a row | `gap-3` |
| Fields in a form | `gap-4` |
| Facts in a grid | `gap-x-8 gap-y-5` |

Use `gap-*` on the parent, never a margin on a child.

## Repeated rows

What repeats down a table, a list or the rail forms vertical lanes. **Give each icon, mark and trailing
action a fixed-width slot with `shrink-0`, even in rows where it is empty.** A lane held together by `gap`
moves whenever a row's text changes length.

A trailing action beside a sentence always takes `shrink-0`, or the text squeezes the button to half its
width.

## Phone

Below `md`, a table is cards (`mobileLayout="cards"`), a `SettingRow` stacks its control under its label,
and a page's `action` takes `className="max-sm:w-full"`. Nothing scrolls sideways but a table left as a
grid and a row of tabs.

## Public authentication

Sign-in, sign-up, recovery and invitation pages use `features/auth/LoginPageShell`: one bordered card over
an animated field of bars. They are the one exception to the flat plane, and it never extends to a
dashboard page. The card keeps its distance from the top whatever it holds, so an error grows it
downward. Reduced motion draws a still field.

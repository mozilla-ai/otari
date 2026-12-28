# Lines

**Lines touch the walls. Text keeps the gutter.**

A page never draws its own line. It stacks shared components, and they draw. If a page
needs a `border-*` to look right, it is using the wrong component.

## The rules

1. **Reach.** Every line and every row fill runs from wall to wall. Text and controls
   keep one gutter on both sides.
2. **Rank.** `border` sits between sections and closes every collection.
   `border-subtle` sits inside a section: under its introduction or toolbar, under
   column heads, between records. A heading, its sentence, a note and a footer get
   space, not lines.
3. **Once.** One boundary, one line. A frame's edge replaces any line that would sit on
   it.
4. **Air.** Measured from the line to the text beside it:

| | Page | Phone, frame, side panel |
| --- | --- | --- |
| Under the page title | 24 | 16 |
| Around a section's introduction | 20 | 16 |
| Around a toolbar or a pager | 12 | 12 |

The **wall** is the container's edge: the rail and the window for a page, its own edge
for a side panel, a dialog, a split column or a frame. The **gutter** is 24 on a page
and in a dialog, 16 on a phone and in a frame or a side panel. Past 1800 of content the
page's gutter grows, so text stays centered and the walls stay put.

## Pick a component

```text
What is it?
 ├── The page itself                 PageStack, with PageIntro first
 ├── A group with a heading          Section (or Band, which writes the heading)
 ├── Records in a table              DataTable, in a TableScrollFrame if it has column widths
 ├── Records in a list               Collection, each row an `otari-gutter`
 ├── Settings                        SettingsGroup of SettingRow and SettingsBlock
 ├── Headline numbers                KpiStrip of KpiCell
 ├── A note                          InfoBanner
 ├── Nothing yet                     EmptyState for a page, `emptyContent` for a table
 └── A plan, a balance, a code block A frame. Never a lone table, never an empty state
```

```tsx
// Correct: no borders, no gaps, no padding. The components own all three.
<PageStack>
  <PageIntro title="Budgets" action={<Button>Add budget</Button>} />
  <Section>
    <h2 className="text-title">Budgets</h2>
    <DataTable … />
  </Section>
  <Section>
    <h2 className="text-title">Spend ceilings</h2>
    <DataTable … />
  </Section>
</PageStack>

// Incorrect: the gap opens a space between a line and its text, and the lines
// stop at the column's edge.
<div className="flex flex-col gap-6">
  <PageIntro title="Budgets" />
  <div className="border-y border-border py-5">…</div>
</div>
```

## How it works

Two inherited lengths, in `design-system.css`. `--gutter` is the space between a wall
and its text. `--bleed` is how much of that gutter the containers above already spent.

- `otari-bleed` gives the gutter back, so the element reaches the wall.
- `otari-gutter` pads what is still owed, so text starts on the gutter at any depth.
- `otari-column` and `otari-frame` start over with walls of their own.

A table's outer cells start on the gutter too. A lane with a width of its own is
`calc(9rem + var(--outer))`, so it keeps its room when it is the first or the last.

`--air` is the space between a line and its text, for the rare element that has to spell
it: `py-(--air)`.

## Decided cases

| Case | Ruling |
| --- | --- |
| Tabs | Their baseline is the line under the title. No second one |
| Empty page | Heading, sentence, button. No line, no box |
| Empty collection | The message sits on the records' gutter, between the same two lines |
| Loading, error | The lines of the loaded state. Only the contents change |
| Hovered, selected row | The fill runs wall to wall. The lines do not change |
| Expanded row, disclosure | One line, after the expanded content |
| Pinned column | Its vertical line shows only while content scrolls behind it |
| KPI strip | `border` between figures and under each full row. The last figure takes the rest of its row |
| Two columns | One vertical line from the line above to the end of the region. Stacked on a phone, one horizontal line |
| Bands of charts | No component has these columns, so the page draws them: one line under each band and one between two charts. Stacked on a phone, one horizontal line |
| Framed groups | 40 of space between them, never a line |

Not lines: control edges, the active-tab marker, chart axes, tree guides.

## The check

`pnpm run e2e:lines` opens every route at 390, 820, 1440 and 2200, with rows, with none
and while loading, plus the side panels, two dialogs, an opened task and the signed-out
catalog, and measures what the browser drew. It names the rule, the place and the element:

```text
reach at y=514: <div> "API KEY SPENT TOKENS" draws a line 24px short on the left
```

Text may not enter the gutter, and a heading or the first words of a row must start
on it. Air is not measured, since the components own it.

A new route is covered as soon as its file exists. One with a parameter needs a sample
address in `e2e/lines.spec.ts`, and the check fails until it has one.

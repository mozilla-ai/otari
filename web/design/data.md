# Tables

`DataTable` is for records with more than one attribute each. One line per record is a `Collection`
([layout.md](layout.md)). Numbers about the whole page are in [metrics.md](metrics.md).

## DataTable

```tsx
// Correct
<DataTable
  ariaLabel="API keys"
  columns={columns}
  rows={rows}
  getRowKey={(row) => row.id}
  isLoading={keys.isLoading}
  emptyContent={<EmptyMessage>No keys match this filter.</EmptyMessage>}
  mobileLayout="cards"
/>

// Incorrect: no keyboard navigation, no sort, no loading state, no cards on a phone
<table className="w-full">…</table>
```

A column is `id`, `header` and `cell`, and then `align`, `isRowHeader`, `allowsSorting`, `description` and
`placeholder`. The names are not `key`, `label`, `render` or `align: "right"`.

- **Every table takes `mobileLayout="cards"`.** Under 768px each row becomes a card: the `isRowHeader` column
  is its title, and the column with id `actions` sits beside it.
- **One column is `isRowHeader`**, usually the name. A screen reader announces it as the row's identity.
- The last lane is `id: "actions"` with `header: "Actions"`, holding a `RowActionRow`
  ([row-actions.md](row-actions.md)).
- A `description` on a column explains its header on hover. Use it when the header is a term.

## How many lanes

**Four to six, the actions included.** A person compares rows on two or three of them, and the rest belong
on the record's page or in `renderDetail`. Never add a lane whose value is the same on every row.

## What goes in a cell

| Cell | Write |
| --- | --- |
| The name | `text-foreground`. Every other cell is `text-muted` or quieter |
| A second fact about the name | `text-caption` under it. One, never two |
| A state | A `Dot` and its word ([indicators.md](indicators.md)) |
| A number, money | `align: "end"`, `text-mono-caption`, through a formatter |
| An id, a URL | `CopyableValue isTruncated` |
| A time | `formatRelative`, with the exact time in a `Tooltip` |
| A link to another record | `text-link underline` |
| Nothing | `—` in `text-subtle`, or the word ([composition.md](composition.md)) |

**Every row is one line, or every row is two.** Never a mix, and never text that wraps.

## Row states

Rest has no fill. Hover is `surface-muted` across the row. Selected is `primary-subtle`. Nothing else
exists: never zebra stripes, never vertical rules, never a bolder header.

`onRowAction` makes the whole row open its record. Then the name needs no link and the menu no "View".

## Lane widths

Most tables need none. When one does, or when its first column pins while it scrolls, wrap it in a
`TableScrollFrame` whose `className` is that table's own class, `otari-<page>-table`.

**The class only works once `src/styles/globals.css` has rules for it.** An invented one compiles and styles
nothing. To add one, copy the nearest existing block there:

```css
/* Correct: a lane named by its column id. The first and last lanes add the page's gutter */
.otari-keys-table .table__column[data-key="state"] { width: 9rem; }
.otari-keys-table .table__cell[data-column="state"] { … }

/* Incorrect: a body cell's data-key is generated, so this matches nothing */
.otari-keys-table .table__cell[data-key="state"] { … }
```

It holds that table's row height, lane widths and pinned lanes. Never its lines, its fill or its header:
`.otari-table` already says those, and `foundation.test.ts` rejects a copy.

## TablePagination

For an endpoint that pages. `page` counts from zero. `rowsOnPage` is how many rows this page drew, and
`total` is null when the endpoint does not count: pass `hasNextFallback` then. Page sizes are
`PAGE_SIZE_OPTIONS`, 25, 50 and 100. Nothing else exists. Filtering and sorting run on the server, or they
only see one page.

## BulkActionBar

Appears while rows are selected, fixed near the bottom of the window, so no row moves under the pointer.
Add selection only when one act on many rows is a real job.

- A destructive button names its count: `Revoke 3`.
- `allMatching` and `canSelectAllMatching` are required. Pass `false` for both when the page cannot act on
  rows it has not loaded.

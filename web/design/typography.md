# Typography

Pick a role by what the text **means**, never by how big you want it. The components already set
theirs: you write a role only for text of your own. A size spelled inline (`text-[13px]`, `text-xs
font-semibold uppercase`) fails `foundation.test.ts`.

## Three families

| Token | Family | For |
| --- | --- | --- |
| `--font-display` | Mozilla Headline | Page titles and one announcement head. Nothing else |
| `--font-sans` | Inter | Everything else. Two weights on the axis: 400 and 550 |
| `--font-mono` | Fira Code | Figures, keys, ids, code. Tabular numerals under a counting value |

## Which role?

```text
Is it the route's name?                   -> PageIntro draws it (text-display)
Is it a group's heading?                  -> Band draws it (text-title)
Is it a number?
 ├── A headline figure                    -> KpiCell draws it (text-mono-figure)
 └── In a row                             -> text-mono-caption
Is it an id, a key or a model name in a row? -> text-mono-caption
Is it a label above a value or a group?   -> text-overline
Is it explaining the value next to it?    -> text-caption
Anything else                             -> text-body, which you inherit. Write nothing
```

## The roles

| Class | Size, weight | For |
| --- | --- | --- |
| `text-display` | 28/34, 550, display | The route's name. One per page, inside `PageIntro` |
| `text-display-sub` | 20/28, 550, display | A first-run announcement. One per page, and most have none |
| `text-heading` | 18/26, 550 | An `EmptyState`'s heading. The component draws it |
| `text-title` | 16/24, 550 | The heading of a band, a panel, a dialog or a settings group |
| `text-body` | 14/20, 400 | The default |
| `text-emphasis` | 14/20, 550 | One emphasized phrase in body text. Never in a table row |
| `text-caption` | 13/19, 400, muted | A second line under a value |
| `text-overline` | 12/18, 550, capitals, subtle | A label above a value or a group, and every column head |
| `text-mono-figure` | 30/36, 400, tabular | A KPI's figure |
| `text-mono-title` | 15 | A key's name inside a 16px heading |
| `text-mono-caption` | 13 | Numbers, ids and states in a row |
| `text-mono-micro` | 11 | Axis ticks |
| `text-mono-overline` | 11, capitals | A mono label above a group |
| `text-shell-label`, `text-shell-secondary`, `text-shell-monogram` | 13, 12, 9 | The rail, menus and top bar. Never a page. The 9px is `Avatar`'s two letters, recognized and not read |

**Nothing on a page is larger than its name.** The 30px figure is mono at 400, which is why it does not compete
with the 28px title. Never make a figure bold.

`text-subtle` is a color and not a role. Put it with one: `text-caption text-subtle`.

```tsx
// Correct
<span className="text-overline">Applies to</span>
<span className="text-body">Every key</span>

// Incorrect: a scale of its own, and a weight the font does not have
<span className="text-xs font-bold uppercase tracking-wider">Applies to</span>
```

## Setting text

- A sentence is at most `max-w-prose` wide.
- One size of text per row, two at most: the name and its caption.
- Never an underline that is not a link.
- Figures that sit above each other or change in place take `tabular-nums`. The mono roles have it.

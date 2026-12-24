# Status and tags

Four marks. They look alike in a list of components and mean different things on a page.

```text
Is it a state the row is in, one of a closed set (Active, Expired, Failed)?
 ├── Yes
 │    ├── In a table or a list    -> Dot and the word
 │    └── On a KPI or a health line -> SeverityMark
 └── No
      ├── Is it an exception beside a name (Unpriced, Key unreadable)?
      │    └── Yes -> Badge
      ├── Does it say what kind of thing this is (Fallback, Pinned)?
      │    └── Yes -> Chip
      └── Can the reader remove it (an applied filter)?
           └── Yes -> DismissChip
```

**Never color alone.** Every mark ships its word: a red-green deficiency removes the only channel
a bare dot has.

## Dot and the word

A row's state. The dot is a 6px square and carries the color. The word stays quiet, and takes the
danger ink only when the state is a failure.

| State | Dot | Word |
| --- | --- | --- |
| Healthy: Active, Success, OK | `bg-success` | `text-muted` |
| Broken, and somebody must act: Failed, Down | `bg-danger` | `text-danger` |
| Ran out on its own: Expired | `bg-danger` | `text-muted` |
| Chosen by a person: Off, Disabled, Archived | `bg-text-subtle` | `text-subtle` |
| Not finished: Starting, Invited, Signed up | `bg-text-subtle` | `text-subtle` |

A state a person chose is never red. Nothing is wrong.

```tsx
// Correct: features/keys/KeyStateMark.tsx
<span className="flex items-center gap-2 whitespace-nowrap text-mono-caption text-muted">
  <Dot className="bg-success" />
  Active
</span>

// Incorrect: a colored pill on every row, so 47 healthy rows shout as loud as 3 broken ones
<Chip tone="success">Active</Chip>

// Incorrect: color is the only thing that says it
<span className="text-success">Active</span>
```

Write the word in sentence case. When a page has a state of its own, put the mark in one component
beside the page and a `Record` from state to tone in it, as `KeyStateMark` does. A cell that picks
a color inline drifts from the next one.

One mark per row. When a row has two facts that could be marked (its state, and whether the last
delivery worked), mark the one a person acts on and print the other as text.

## Badge

`tone` is `muted` or `warn`. Nothing else exists. Its child is a string.

An exception beside a name, on the few rows that have it: `config.yml`, `Unpriced`. When most rows
would wear it, it is a column.

```tsx
// Correct
<span className="text-foreground">{model.name}</span>
<Badge tone="warn">Unpriced</Badge>

// Incorrect: true of nearly every row, so it says nothing. Mark the exception
<Badge tone="muted">Enabled</Badge>
```

## Chip

`tone` is `neutral` (the default), `accent`, `success`, `warning`, `danger` or `info`. `size` is `sm`
(the default) or `md`. Nothing else exists.

What kind of thing this is, or a verdict on one record's own page. Use `neutral` until the tag is
a verdict.

```tsx
// Correct: a category
<Chip>Fallback</Chip>

// Incorrect: `className` is for position, never for a fill of its own
<Chip className="bg-chart-cat-3">Fallback</Chip>
```

## SeverityMark

`severity` is `{ status: "ok" | "warn" | "alert", word }`. For a KPI's meta line and a health
summary, where the word is a judgement and not a stored state. In a row, use a `Dot`.

## DismissChip and Kbd

- `DismissChip`: an applied filter with a remove control. Its row sets `pointer-coarse:gap-y-5`, so
  two 44px targets never overlap. Inside `FilterChips` you never place it yourself.
- `Kbd`: a key to press, beside the control it triggers. Never in a sentence.
- `Avatar`: a person or a workspace. Takes `initials`, not a name.

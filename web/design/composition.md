# Composition

What goes on a screen, and what does not. The components are easy to get right. This is where
screens go wrong.

## Does it earn its place?

Ask of every element, in this order:

```text
Did the request ask for it, or does a person need it to act?
 ├── No  -> leave it out
 └── Yes
      ├── Is it already on this screen, in any form?
      │    └── Yes -> leave it out. Each fact appears once
      ├── Would it be the same for every person, every day?
      │    └── Yes -> leave it out. Fixed text is read once and scrolled past after
      └── No -> place it
```

- **Never pad a component to fill its shape.** Asked for two numbers, show two numbers. A
  third figure invented to complete a row is a claim nobody asked for and somebody has to
  maintain. Two numbers do not make a `KpiStrip`: write them as a sentence in their own `Section`, above
  the rows they count: `1,284 delivered this week, 17 failed`.
- **No sentence under a title explaining the page.** The title and the content say what it is.
- **Nothing on the page is larger than its title.**
- **One way at a time.** When there are several ways to do a thing, show one and a control to
  switch. Never stack them.
- **Invent no data.** When the API does not return a value, leave the lane out. Never derive a
  "success rate" or a trend it does not send.

```tsx
// Correct: the heading names the group, the field names the value
<h2 className="text-title">Invite people</h2>
<CopyField label="Your invite link" value={url} />

// Incorrect: one fact, twice, 20px apart
<h2 className="text-title">Invite link</h2>
<CopyField label="Your invite link" value={url} />
```

## Quiet by default

Color is for the exception. In a table where 47 of 50 rows are healthy, the 3 that are not
must be the only thing with color, or nobody finds them.

- One status per row. A second colored mark on the same row competes with the first.
- One `primary` button per band. One accent.
- A row's name is its only emphasis: it is `text-foreground`, and every other cell is `text-muted` or
  quieter.
- How to draw a status: [indicators.md](indicators.md).

## Order

Put first what is broken, then what it costs, then everything else.

- Page: title and its one action, then a standing problem, then the subject.
- Table lanes: name, state, what it applies to, numbers (right-aligned), time, actions.
- A table's default sort answers the page's question: the newest, or the most expensive.
- Dialog: the field that names the object is first and has focus.

## A value that is missing

| It is | Show |
| --- | --- |
| Unknown, or this row has none | `—` in `text-subtle` |
| A real answer that happens to be nothing | The word: `None`, `Never`, `No limit`. Write it yourself: `formatRelative` says "never" |
| Zero, and measured | `0` or `$0.00` |
| Money not known yet | Never `$0.00`. `—`, or leave the lane out |
| Failed to load | `ErrorBanner`. Never a dash, which reads as "none" |

`$0.00` for a cost nobody measured is a wrong answer, and a confident one.

## A value that is long

**A table row is one line.** A row that wraps breaks the rhythm of every row under it.

```text
Is it an id, a key or a URL somebody copies?
 ├── Yes -> CopyableValue isTruncated, in a lane with a width
 └── No
      ├── Is it in a table?       -> truncate, with title={value}
      └── Is it in prose or a detail panel? -> let it wrap, with break-words
```

**Cut only what does not fit.** Give the name's lane the largest `max-w-*` that still fits the table at 1280px:
`max-w-md` with five lanes, `max-w-2xl` with two or three. A name cut beside empty space is a mistake.

Never `break-all` on a name or a URL in a table: it splits "security" into "securit" and "y".
Never let a table scroll sideways at 1280px or wider. Cut a lane instead.

## Words

- Sentence case everywhere: `Create API key`, `Last used`. Only `text-overline` draws capitals,
  and it does it in CSS.
- Name the thing and what happened. Cut "successfully", "please", "simply" and "easily".
- Say it as a phrase. `3 of 5 answered`, never `3/5 ans.` and never `9× 1m 11s`.
- A button is a verb and its object: `Add provider`. Never `Submit`, `OK` or `Yes`.
- No exclamation marks, no emoji.
- A person holds an **API key**, never a token. The company is **Mozilla AI**.
- A count agrees with its noun: `1 key`, `2 keys`.

| Instead of | Write |
| --- | --- |
| "An error occurred" | "Could not reach Anthropic" |
| "Invalid input" | "No spaces. Use a hyphen." |
| "Are you sure?" | "Applications using this key stop working now." |
| "Webhook created successfully!" | Nothing. The row appeared |
| "Manage your webhooks here" | Nothing. The title says it |

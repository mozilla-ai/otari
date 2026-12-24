# Buttons and actions

A `Button` does something. Something that goes somewhere is a link. An action on a table row is a
`RowAction`, in [row-actions.md](row-actions.md).

## Button

`variant` is `primary`, `ghost` or `danger`. Nothing else exists. `ghost` is the default.

- `primary`: the one thing its band is for. Filled teal.
- `ghost`: everything else. A 1px edge, no fill.
- `danger`: hard to undo. Unfilled, so it never reads as a second primary.

```text
Does it delete a record?
 ├── Yes -> a ghost trigger that opens a ConfirmDialog (row-actions.md)
 └── No
      ├── Is it destructive or hard to undo?
      │    └── Yes -> ConfirmButton (row-actions.md)
      ├── Is it the one thing this band is for?
      │    └── Yes -> variant="primary"
      └── Default -> variant="ghost"
```

**One primary per band.** A page with a create action in its `PageIntro` and a Save in a settings
group has two primaries, and both are right: the bands are read one at a time. Two in one band
leave the reader with no idea which the band wants.

```tsx
// Correct
<Button variant="primary" onPress={openCreate}>Create API key</Button>
<Button onPress={exportCsv}>Export CSV</Button>

// Incorrect: "outline" does not exist. Through HeroUI's own Button it compiles and paints nothing
<Button variant="outline" onPress={exportCsv}>Export CSV</Button>
```

- `size` is `sm` 32px, `md` 36px (the default) or `lg` 40px. Never a height of your own.
- `isPending` blocks the press and dims to 0.4. It draws no spinner. Never pair it with `isDisabled`
  for the same condition.
- **No icon in a text button.** The words already say it, and most create buttons here have none.

## A create action

**It lives in the heading row of the collection it adds to**: `PageIntro`'s `action` when the page
is one collection, that band's `action` when there are several. An empty state repeats it and opens
the same dialog. **It always opens a `FormDialog`** ([dialogs.md](dialogs.md)).

**The trigger and the submit say the same words. The dialog's title names the object.**

| Trigger | Title | Submit |
| --- | --- | --- |
| Create API key | New API key | Create API key |
| Add provider | New provider | Add provider |

- **Create** is for a thing born here: a key, a workspace, a policy.
- **Add** attaches something that exists elsewhere: a provider, an MCP server, a member, a URL.
- *Invite* and *Claim* keep their own verb, and the title may repeat it: `Invite member` for all three.

```tsx
// Correct
<PageIntro title="API keys" action={
  <Button variant="primary" onPress={openCreate}>Create API key</Button>
} />

// Incorrect: a second word for the same act, and an icon that repeats it
<Button variant="primary" onPress={openCreate}><FiPlus /> New key</Button>
```

## IconButton

For a control with no room for words, whose glyph everyone knows: close, copy, expand. `label` is
required and says what it does, not what it looks like. Wrap it in a `Tooltip` with the same words.
When a glyph needs explaining, use a `Button` with text.

```tsx
// Correct
<IconButton label="Close" onPress={onClose}><FiX aria-hidden className="size-4" /></IconButton>

// Incorrect: names the shape
<IconButton label="X icon" onPress={onClose}><FiX aria-hidden className="size-4" /></IconButton>
```

## Copy and refresh

| Component | Use for |
| --- | --- |
| `CopyableValue` | An id or a URL in a row or a sentence. `isTruncated` when its lane is narrow |
| `CopyField` | A value handed over to paste elsewhere, with its label. `isMultiline` for a snippet |
| `CopyButton` | The copy control alone, beside something you already draw |
| `CodeBlock` | Code. `isBounded` inside a dialog, so a long snippet scrolls in place |
| `RefreshButton` | A refetch. Pass `updatedAt`, or its freshness line is empty |

On a page, wrap a `CopyField` in `max-w-xl`. It fills its parent, and across a full page the copy button lands
a thousand pixels from the value.

A credential is always `concealed`: `CONCEALED_SECRET`, or `concealedFingerprint` when the reader has
to tell two keys apart. Copy copies the real value either way.

```tsx
// Correct
<CopyField label="API key" value={secret} concealed={CONCEALED_SECRET} />

// Incorrect: a secret on screen in every screen share
<CopyField label="API key" value={secret} />
```

## Places

A ghost's edge is too loud in a row of ghosts, so some containers drop it. The class goes on the
container and never on the button:

`.otari-toolbar` · `.otari-table` · `.otari-pagination` · `.otari-bulk-bar` · `.otari-breakdown` ·
`.otari-rail` · `.otari-setup-actions` · `.otari-auth-actions` · `.otari-actions`

- `Toolbar`, `DataTable`, `TablePagination` and `BulkActionBar` put theirs on for you.
- `.otari-actions` is the one you write by hand: a row of inline or suggested actions.
- `.otari-setup-actions` and `.otari-auth-actions` belong to the first-run sheet and the sign-in pages.
- `.otari-toolbar` and `.otari-pagination` also set field height ([forms.md](forms.md)).

An icon-only ghost has no edge anywhere.

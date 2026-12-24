# Row actions and destructive actions

## A row's actions are one menu

Put them in a `RowActionRow`. It draws one three-dot menu, so every table has its actions in the same
place, and each is spelled out in words.

```tsx
// Correct
<RowActionRow>
  <RowAction icon={FiClock} label="History" onPress={toggleHistory} />
  <RowAction icon={FiEdit2} label="Edit…" onPress={openEdit} />
  <RowAction icon={FiTrash2} label="Delete…" isDestructive onPress={() => setPendingDelete(row)} />
</RowActionRow>

// Incorrect: a lane of buttons on every row, repeated down the table
<Button size="sm" onPress={openEdit}>Edit</Button>
<Button size="sm" variant="danger" onPress={remove}>Delete</Button>
```

- **An ellipsis means it asks before it acts**: `Edit…`, `Delete…`. No ellipsis means it happens now.
- **`isDestructive`** marks delete, remove, revoke and deactivate. List those last.
- **A toggle names what it will do**: `Pause`, then `Resume`.
- **A refused action stays, disabled, with its reason** in `ariaLabel`. The menu prints the reason.
- `RowMenu` is the same menu from data, when an item needs a `hint` under it.
- A row that opens a detail uses `onRowAction` on the table. Never a "View" item.

One act has one glyph:

| Act | Glyph | Act | Glyph |
| --- | --- | --- | --- |
| Edit, Rename | `FiEdit2` | Delete | `FiTrash2` |
| Remove from a group | `FiUserMinus` | Remove a grant | `FiUserX` |
| Revoke an invitation | `FiXCircle` | Grant operator access | `FiShield` |
| Block, Deactivate | `FiSlash` | Unblock, Reactivate | `FiCheckCircle` |
| Disable, Pause | `FiPause` | Enable, Resume | `FiPlay` |
| Regenerate | `FiRefreshCw` | Archive | `FiArchive` |
| Restore | `FiRotateCcw` | Make default | `FiStar` |
| History | `FiClock` | Examples | `FiList` |
| Test | `FiActivity` | Set a rate | `FiTag` |

An X takes something away. A strike turns something off.

## Which confirmation?

```text
Does it delete a record?
 ├── Yes -> ConfirmDialog, always, for one row or many
 └── No
      ├── Is it destructive (regenerate, archive, reset)?
      │    ├── On the page -> ConfirmButton
      │    └── In a row    -> ConfirmRowAction
      └── Can one call undo it (disable, pause)?
           └── Yes -> no confirmation. A Toast with Undo when the result is out of sight
```

## ConfirmDialog

The trigger only opens it. The dialog says what the act costs, and its confirm button names the
consequence.

```tsx
// Correct
<ConfirmDialog
  isOpen={pendingDelete !== undefined}
  onOpenChange={(open) => {
    if (open) return
    setPendingDelete(undefined)
    remove.reset()
  }}
  heading="Delete API key"
  body={
    pendingDelete ? `Applications using ${pendingDelete.name} stop working now.` : ""
  }
  confirmLabel="Delete permanently"
  isPending={remove.isPending}
  error={remove.error}
  onConfirm={confirmDelete}
/>

// Incorrect: asks what the reader already answered, and says nothing about the cost
<ConfirmDialog heading="Are you sure?" body="This cannot be undone." confirmLabel="Yes" … />
```

- **Hold the row in `pendingDelete`**, `undefined` when closed. `onSuccess` clears it. Guard
  the body as above, or the dialog reads "undefined" while it closes.
- **Reset the mutation on close**, or the next row's dialog opens showing the last row's error.
- **Its `error` is the only place the failure shows.** The page's `ErrorBanner` leaves this mutation
  out: a message behind the backdrop is one nobody reads.
- `confirmVariant` is `danger` by default. Pass `primary` when nothing is destroyed.
- For a bulk delete, the button names the count: `Revoke 3`.

## ConfirmButton and ConfirmRowAction

The first press arms it, the second acts. The trigger is neutral and names the object, and the armed
button is danger and names the consequence. A row's version, inside its menu, asks in a dialog.

```tsx
// Correct
<ConfirmButton confirmLabel="Reset to default" onConfirm={reset}>Reset price</ConfirmButton>

// Incorrect: one word twice, so nothing says what changed
<ConfirmButton confirmLabel="Reset" onConfirm={reset}>Reset</ConfirmButton>
```

Never remove the Cancel that appears when it arms. The two edges differ by 1.17:1, so for a
red-green deficiency the second button is the only sign that anything happened.

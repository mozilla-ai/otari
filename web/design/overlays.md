# Overlays

```text
Must the reader interact with what appears?
 ├── No  -> Tooltip
 └── Yes
      ├── Is it about the control that opened it? -> Popover
      ├── Is it one record from a list?           -> PeekPanel (layout.md)
      └── Does it want full attention?            -> a dialog (dialogs.md)
```

## Tooltip

**Never the only place something is said.** It does not exist on a phone. Two uses, and nothing else:

- **A repetition**: the name of an icon-only control that already has its `aria-label`.
- **Precision**: the exact time beside "6m ago".

Anything a person needs in order to act goes on the page: a `description`, a `text-caption`, a `Badge`.

```tsx
// Correct: a native control takes the trigger's props, so there is one element
<Tooltip content="Delete">
  {(props) => (
    <button {...props} type="button" aria-label="Delete">
      <FiTrash2 aria-hidden className="h-3.5 w-3.5" />
    </button>
  )}
</Tooltip>

// Correct: text is wrapped, which makes it reachable from the keyboard
<Tooltip content="2026-09-11 14:02:11 UTC"><span className="text-caption">6m ago</span></Tooltip>

// Incorrect: a disabled control takes no focus, so nobody who needs the reason gets it
<Tooltip content="An owner manages this key"><RowAction isDisabled label="Revoke…" … /></Tooltip>
```

- **Wrapping a native `<button>` makes two buttons in the accessibility tree.** Use the function form.
  `Button` and `IconButton` take the wrapper: their props are not the DOM's.
- It opens after 300ms, set in the component. Pass `delay={0}` only for something hovered to be read, such as
  a key's fingerprint.
- One short phrase, with no full stop.

## Popover

Anchored to its trigger and takes focus: a column picker, a small choice about one thing. Never a form with a
submit, which is a `FormDialog`.

```tsx
// Correct
<Popover label="Columns" trigger={<Button>Columns</Button>}>{choices}</Popover>

// Incorrect: a span is not pressable, so the panel never opens and nothing reports it
<Popover label="Columns" trigger={<span>Columns</span>}>{choices}</Popover>
```

- `label` is required. A heading drawn inside does not name the panel.
- The trigger is a `Button` or an `IconButton`, never a native `<button>`.
- `padding="none"` when its sections have lines of their own. `placement="bottom end"` when its trigger is at
  the right edge.
- It holds its own open state. Pass `isOpen` and `onOpenChange` only when something else has to close it.

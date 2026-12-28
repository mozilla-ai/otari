# Dialogs

```text
Is the person creating or editing an object?
 ├── Yes -> FormDialog. Every one of them
 └── No
      ├── Is its whole job "are you sure"?
      │    └── Yes -> ConfirmDialog (row-actions.md)
      ├── Is it a step, a receipt, something to read and copy?
      │    └── Yes -> Dialog
      ├── Is it reading one record from a list?
      │    └── Yes -> PeekPanel, not a dialog (layout.md)
      └── Is it a small choice about the control that opened it?
           └── Yes -> Popover (overlays.md)
```

A dialog never opens a dialog.

`size` is `sm` 440 for one or two fields, `md` 520 (the default), or `lg` 640 for tabs or six fields
and up. Nothing else exists, and a `w-[…]` on a dialog does nothing. Under 640px each is a full sheet.

## FormDialog

```tsx
// Correct: the title names the object, the submit repeats the trigger
<FormDialog
  isOpen={isOpen}
  onOpenChange={onOpenChange}
  title="New API key"
  submitLabel="Create API key"
  onSubmit={submit}
  isPending={create.isPending}
  error={create.error}
  isDirty={isDirty}
>
  <Field label="Name" value={name} onChange={setName} autoFocus shouldReserveMessage={false} />
</FormDialog>

// Incorrect: the title restates the button, and the submit is a third name for the act
<FormDialog title="Create API key" submitLabel="Submit" …>
```

- **Create**: title "New API key", submit "Create API key". **Edit**: title "Edit API key", submit
  "Save".
- **`shouldReserveMessage={false}` on every field with no `description`.** It is on by default, and
  leaves a 23px hole under a field with nothing to say.
- The first field takes `autoFocus`. Fields fill the dialog, so set no width.
- `description` is for a consequence, such as "The key is shown once". Most dialogs have none.
- The submit keeps its fill while it runs, and the dialog blocks the second press for you.
- **When the mutation returns something to hand over** (a key's secret), swap the children and set
  `submitLabel="Done"`. The frame stays put.
- **An empty state stays mounted while its dialog is open.** Focus returns to it. When creating the
  first row removes it, pass `returnFocusRef` pointing at the button that survives.

### A draft is fresh on every open and untouched through the exit

Reset on the way in, never on the way out: the dialog is still visible while it animates away, and
clearing it then blanks it in front of the reader.

**The component that renders the `FormDialog` owns the draft and the mutation.** The page owns
`isOpen` and a counter that keys the mount.

```tsx
// Correct: the key remounts both the fields and the mutation
const [openCount, setOpenCount] = useState(0)
const openCreate = () => {
  setOpenCount((n) => n + 1)
  setIsOpen(true)
}
<CreateKeyDialog key={openCount} isOpen={isOpen} onOpenChange={setIsOpen} />

// Incorrect: the mutation lives on the page, so a failed create's error greets the next open
const create = useCreateKey()
<CreateKeyDialog key={openCount} error={create.error} … />
```

**`isDirty` comes from `useDirtySnapshot`.** Hand it every field. It arms "Unsaved changes" in the
footer when Escape or an outside click would lose work. A default that arrives late (a roster, the
first budget) is not a change: seed the state from it, or call the hook's `reset`.

```tsx
// Correct
const { isDirty } = useDirtySnapshot({ name, target, conditions })

// Incorrect: right for a create, wrong for the same form editing
const isDirty = name !== "" || target !== ""
```

## Dialog

A header, a scrolling body and a footer, for something presented and not submitted. The body has no
padding: **every child is a `DialogSection`**, which brings its own padding and line.

```tsx
// Correct
<Dialog isOpen={isOpen} onOpenChange={setIsOpen} title="Connect your agent"
  actions={<Button onPress={close}>Done</Button>}>
  <DialogSection>
    <CopyField label="API key" value={secret} concealed={CONCEALED_SECRET} />
  </DialogSection>
</Dialog>

// Incorrect: a form in a Dialog, so its pending and error states are yours to build
<Dialog title="New key" actions={<Button onPress={create}>Create</Button>}>
  <Field label="Name" value={name} onChange={setName} />
</Dialog>
```

- `status` pins a live readout above the footer, so a long body never pushes it out of sight.
- `isAnnouncement` is for the first-run sheet alone.
- `isScanning` sweeps the frame's edge **only while the product waits for something real**, and
  stops when it lands. Never use it for a normal load.

## Closing

Every dialog closes on Escape and an outside click. Pass `isDismissable={false}` for two reasons only:
a secret shown once, and a step whose dismissal the server records.
